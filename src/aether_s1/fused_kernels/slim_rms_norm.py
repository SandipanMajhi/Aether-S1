import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(
    X,
    W,
    Y,
    stride_x_row,
    stride_y_row,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE

    # Load input in FP32 for numerical stability
    x = tl.load(
        X + row * stride_x_row + cols,
        mask=mask,
        other=0.0
    ).to(tl.float32)

    # RMS = sqrt(mean(x^2) + eps)
    variance = tl.sum(x * x, axis=0) / HIDDEN_SIZE
    inv_rms = tl.rsqrt(variance + EPS)

    # Load learnable scale parameter
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    # Normalize and scale
    y = x * inv_rms * w

    # Store in output dtype
    tl.store(
        Y + row * stride_y_row + cols,
        y,
        mask=mask
    )


class SlimRMSNormTriton(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.hidden_size = hidden_size

    def forward(self, hidden_states):
        assert hidden_states.shape[-1] == self.hidden_size
        assert hidden_states.is_cuda

        input_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size).contiguous()

        output = torch.empty_like(x)

        hidden_size = self.hidden_size

        # Next power of 2
        block_size = triton.next_power_of_2(hidden_size)

        num_rows = x.shape[0]

        _rms_norm_kernel[(num_rows,)](
            x,
            self.weight,
            output,
            x.stride(0),
            output.stride(0),
            HIDDEN_SIZE=hidden_size,
            EPS=self.variance_epsilon,
            BLOCK_SIZE=block_size,
        )

        return output.reshape(input_shape)