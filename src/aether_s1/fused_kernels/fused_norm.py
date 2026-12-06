"""Fused RMSNorm in Triton with forward, backward, and autograd support.

Run the built-in verification suite with:

    python -m aether_s1.fused_kernels.fused_norm
    # or, from the repo root
    python src/aether_s1/fused_kernels/fused_norm.py

The suite compares forward and backward results against a pure-PyTorch
reference across dtypes, hidden sizes, input ranks, non-contiguous inputs,
dtype promotion, and edge cases.
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rms_norm_fwd_kernel(
    X,
    W,
    Y,
    INV_RMS,
    stride_x_row,
    stride_y_row,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE

    x = tl.load(
        X + row * stride_x_row + cols,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    variance = tl.sum(x * x, axis=0) / HIDDEN_SIZE
    inv_rms = tl.rsqrt(variance + EPS)

    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    y = x * inv_rms * w

    tl.store(
        Y + row * stride_y_row + cols,
        y,
        mask=mask,
    )
    tl.store(INV_RMS + row, inv_rms)


@triton.jit
def _rms_norm_bwd_kernel(
    DY,
    X,
    W,
    DX,
    INV_RMS,
    stride_dy_row,
    stride_x_row,
    stride_dx_row,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE

    dy = tl.load(
        DY + row * stride_dy_row + cols,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    x = tl.load(
        X + row * stride_x_row + cols,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.load(INV_RMS + row)

    wdy = w * dy
    s = tl.sum(wdy * x, axis=0)
    coef = inv_rms * inv_rms * inv_rms * s / HIDDEN_SIZE

    dx = wdy * inv_rms - x * coef
    tl.store(
        DX + row * stride_dx_row + cols,
        dx,
        mask=mask,
    )


@triton.jit
def _rms_norm_bwd_dw_partial_kernel(
    DY,
    X,
    INV_RMS,
    PARTIALS,
    NUM_ROWS,
    stride_dy_row,
    stride_x_row,
    HIDDEN_SIZE: tl.constexpr,
    PADDED_HIDDEN: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_block = tl.program_id(0)
    col_block = tl.program_id(1)

    cols = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    start = row_block * ROWS_PER_BLOCK
    end = tl.minimum(start + ROWS_PER_BLOCK, NUM_ROWS)
    for row in range(start, end):
        dy = tl.load(
            DY + row * stride_dy_row + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            X + row * stride_x_row + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        inv_rms = tl.load(INV_RMS + row)
        acc += dy * x * inv_rms

    tl.store(PARTIALS + row_block * PADDED_HIDDEN + cols, acc, mask=mask)


@triton.jit
def _rms_norm_bwd_dw_reduce_kernel(
    PARTIALS,
    DW,
    NUM_ROW_BLOCKS,
    HIDDEN_SIZE: tl.constexpr,
    PADDED_HIDDEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    col_block = tl.program_id(0)

    cols = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE

    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for row_block in range(NUM_ROW_BLOCKS):
        acc += tl.load(
            PARTIALS + row_block * PADDED_HIDDEN + cols,
            mask=mask,
            other=0.0,
        )

    tl.store(DW + cols, acc, mask=mask)


def _num_warps(block_size):
    if block_size < 128:
        return 1
    return max(4, min(16, block_size // 256))


class _RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        hidden_size = x.shape[-1]
        out_dtype = torch.result_type(x, weight)

        y = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        inv_rms = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)

        block_size = triton.next_power_of_2(hidden_size)
        _rms_norm_fwd_kernel[(x.shape[0],)](
            x,
            weight,
            y,
            inv_rms,
            x.stride(0),
            y.stride(0),
            HIDDEN_SIZE=hidden_size,
            EPS=eps,
            BLOCK_SIZE=block_size,
            num_warps=_num_warps(block_size),
        )

        ctx.save_for_backward(x, weight, inv_rms)
        ctx.hidden_size = hidden_size
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, inv_rms = ctx.saved_tensors
        hidden_size = ctx.hidden_size

        dy = dy.contiguous()
        dx = torch.empty_like(x)

        needs_dw = ctx.needs_input_grad[1]
        dw = (
            torch.empty(hidden_size, dtype=torch.float32, device=x.device)
            if needs_dw
            else None
        )

        block_size = triton.next_power_of_2(hidden_size)
        _rms_norm_bwd_kernel[(x.shape[0],)](
            dy,
            x,
            weight,
            dx,
            inv_rms,
            dy.stride(0),
            x.stride(0),
            dx.stride(0),
            HIDDEN_SIZE=hidden_size,
            BLOCK_SIZE=block_size,
            num_warps=_num_warps(block_size),
        )

        if needs_dw:
            rows_per_block = 128
            col_block = min(256, triton.next_power_of_2(hidden_size))
            num_col_blocks = triton.cdiv(hidden_size, col_block)
            padded_hidden = num_col_blocks * col_block
            num_row_blocks = triton.cdiv(x.shape[0], rows_per_block)

            partials = torch.empty(
                (num_row_blocks, padded_hidden),
                dtype=torch.float32,
                device=x.device,
            )
            _rms_norm_bwd_dw_partial_kernel[(num_row_blocks, num_col_blocks)](
                dy,
                x,
                inv_rms,
                partials,
                x.shape[0],
                dy.stride(0),
                x.stride(0),
                HIDDEN_SIZE=hidden_size,
                PADDED_HIDDEN=padded_hidden,
                ROWS_PER_BLOCK=rows_per_block,
                BLOCK_SIZE=col_block,
                num_warps=_num_warps(col_block),
            )
            _rms_norm_bwd_dw_reduce_kernel[(num_col_blocks,)](
                partials,
                dw,
                num_row_blocks,
                HIDDEN_SIZE=hidden_size,
                PADDED_HIDDEN=padded_hidden,
                BLOCK_SIZE=col_block,
                num_warps=_num_warps(col_block),
            )
            dw = dw.to(weight.dtype)

        return dx, dw, None


def fused_rms_norm(hidden_states, weight, eps=1e-6):
    """Apply RMSNorm to the last dimension of ``hidden_states``."""
    hidden_size = weight.numel()
    if hidden_states.shape[-1] != hidden_size:
        raise ValueError(
            f"expected last dimension {hidden_size}, "
            f"got {hidden_states.shape[-1]}"
        )

    weight = weight.contiguous()

    shape = hidden_states.shape
    x = hidden_states.reshape(-1, hidden_size)
    if not x.is_contiguous():
        x = x.contiguous()

    y = _RMSNormFunction.apply(x, weight, eps)
    return y.reshape(shape)


class FusedRMSNorm(nn.Module):
    """Drop-in RMSNorm module backed by the Triton forward/backward kernels."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.hidden_size = hidden_size

    def forward(self, hidden_states):
        return fused_rms_norm(hidden_states, self.weight, self.variance_epsilon)


_TOLERANCES = {
    torch.float32: {"atol": 1e-4, "rtol": 1e-4},
    torch.float16: {"atol": 2e-2, "rtol": 2e-2},
    torch.bfloat16: {"atol": 2e-1, "rtol": 3e-2},
}


def _reference_rms_norm(x, weight, eps):
    input_dtype = x.dtype
    xf = x.to(torch.float32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return weight * xf.to(input_dtype)


def _check_forward(device, dtype, shape, hidden_size, eps):
    weight = torch.randn(hidden_size, device=device, dtype=dtype)
    x = torch.randn(shape, device=device, dtype=dtype)

    y = fused_rms_norm(x, weight, eps)
    y_ref = _reference_rms_norm(x, weight, eps)

    assert y.shape == y_ref.shape, (y.shape, y_ref.shape)
    assert y.dtype == y_ref.dtype, (y.dtype, y_ref.dtype)
    torch.testing.assert_close(y, y_ref, **_TOLERANCES[dtype])


def _check_backward(device, dtype, shape, hidden_size, eps):
    x0 = torch.randn(shape, device=device, dtype=dtype)
    w0 = torch.randn(hidden_size, device=device, dtype=dtype)
    dy = torch.randn(shape, device=device, dtype=dtype)

    x = x0.detach().clone().requires_grad_(True)
    w = w0.detach().clone().requires_grad_(True)
    y = fused_rms_norm(x, w, eps)
    y.backward(dy)

    x_ref = x0.detach().clone().requires_grad_(True)
    w_ref = w0.detach().clone().requires_grad_(True)
    y_ref = _reference_rms_norm(x_ref, w_ref, eps)
    y_ref.backward(dy)

    torch.testing.assert_close(x.grad, x_ref.grad, **_TOLERANCES[dtype])
    torch.testing.assert_close(w.grad, w_ref.grad, **_TOLERANCES[dtype])


def _check_non_contiguous(device, dtype, hidden_size, eps):
    base = torch.randn(3, 5, hidden_size, device=device, dtype=dtype)
    x = base.transpose(0, 1)
    weight = torch.randn(hidden_size, device=device, dtype=dtype)

    assert not x.is_contiguous()
    y = fused_rms_norm(x, weight, eps)
    y_ref = _reference_rms_norm(x, weight, eps)
    assert y.shape == x.shape
    torch.testing.assert_close(y, y_ref, **_TOLERANCES[dtype])

    dy = torch.randn(3, 5, hidden_size, device=device, dtype=dtype).transpose(0, 1)
    assert not dy.is_contiguous()

    x1 = x.detach().clone().requires_grad_(True)
    w1 = weight.detach().clone().requires_grad_(True)
    fused_rms_norm(x1, w1, eps).backward(dy)

    x2 = x.detach().clone().requires_grad_(True)
    w2 = weight.detach().clone().requires_grad_(True)
    _reference_rms_norm(x2, w2, eps).backward(dy)

    torch.testing.assert_close(x1.grad, x2.grad, **_TOLERANCES[dtype])
    torch.testing.assert_close(w1.grad, w2.grad, **_TOLERANCES[dtype])


def _check_dtype_promotion(device, input_dtype, weight_dtype, hidden_size, eps):
    weight = torch.randn(hidden_size, device=device, dtype=weight_dtype)
    x = torch.randn(2, hidden_size, device=device, dtype=input_dtype)

    y = fused_rms_norm(x, weight, eps)
    y_ref = _reference_rms_norm(x, weight, eps)

    assert y.dtype == y_ref.dtype, (y.dtype, y_ref.dtype)
    torch.testing.assert_close(y, y_ref, **_TOLERANCES[input_dtype])


def _check_zero_rows(device, dtype, hidden_size, eps):
    weight = torch.randn(hidden_size, device=device, dtype=dtype)
    x = torch.empty(0, hidden_size, device=device, dtype=dtype)
    y = fused_rms_norm(x, weight, eps)
    assert y.shape == (0, hidden_size)
    assert y.dtype == x.dtype


def _check_small_inputs(device, dtype, eps):
    weight = torch.randn(64, device=device, dtype=dtype)
    x = torch.full((3, 64), 1e-8, device=device, dtype=dtype)
    y = fused_rms_norm(x, weight, eps)
    y_ref = _reference_rms_norm(x, weight, eps)
    torch.testing.assert_close(y, y_ref, **_TOLERANCES[dtype])


def _check_module(device, dtype, hidden_size, eps):
    module = FusedRMSNorm(hidden_size, eps=eps).to(device=device, dtype=dtype)
    with torch.no_grad():
        module.weight.copy_(torch.randn_like(module.weight))

    x = torch.randn(2, 4, hidden_size, device=device, dtype=dtype)
    y = module(x)
    y_ref = _reference_rms_norm(x, module.weight.detach(), eps)

    assert y.shape == x.shape
    torch.testing.assert_close(y, y_ref, **_TOLERANCES[dtype])


def _check_shape_mismatch(device, dtype, hidden_size, eps):
    weight = torch.randn(hidden_size, device=device, dtype=dtype)
    x = torch.randn(2, hidden_size // 2, device=device, dtype=dtype)
    try:
        fused_rms_norm(x, weight, eps)
    except ValueError:
        return
    raise AssertionError("expected ValueError for a mismatched last dimension")


def _check_non_contiguous_weight(device, dtype, hidden_size, eps):
    base = torch.randn(hidden_size * 2, device=device, dtype=dtype)
    weight = base[::2]
    assert not weight.is_contiguous()

    x = torch.randn(3, hidden_size, device=device, dtype=dtype)
    y = fused_rms_norm(x, weight, eps)
    y_ref = _reference_rms_norm(x, weight, eps)
    torch.testing.assert_close(y, y_ref, **_TOLERANCES[dtype])

    dy = torch.randn(3, hidden_size, device=device, dtype=dtype)

    base1 = base.detach().clone().requires_grad_(True)
    w1 = base1[::2]
    x1 = x.detach().clone().requires_grad_(True)
    fused_rms_norm(x1, w1, eps).backward(dy)

    base2 = base.detach().clone().requires_grad_(True)
    w2 = base2[::2]
    x2 = x.detach().clone().requires_grad_(True)
    _reference_rms_norm(x2, w2, eps).backward(dy)

    torch.testing.assert_close(x1.grad, x2.grad, **_TOLERANCES[dtype])
    torch.testing.assert_close(base1.grad, base2.grad, **_TOLERANCES[dtype])


def _run(name, fn):
    try:
        fn()
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        return False
    print(f"[PASS] {name}")
    return True


def run_all_tests():
    if not torch.cuda.is_available():
        print("SKIP: CUDA is required")
        return True

    device = "cuda"
    eps = 1e-6
    torch.manual_seed(0)

    ok = True
    dtypes = (torch.float32, torch.float16, torch.bfloat16)
    forward_sizes = (1, 100, 1152, 2048, 4096, 8192)
    backward_sizes = (1, 100, 1152, 4096, 8192)

    for dtype in dtypes:
        for hidden_size in forward_sizes:
            ok &= _run(
                f"forward dtype={dtype} hidden={hidden_size} shape=(4,{hidden_size})",
                lambda d=dtype, h=hidden_size: _check_forward(
                    device, d, (4, h), h, eps
                ),
            )

        for hidden_size in backward_sizes:
            ok &= _run(
                f"backward dtype={dtype} hidden={hidden_size} shape=(4,{hidden_size})",
                lambda d=dtype, h=hidden_size: _check_backward(
                    device, d, (4, h), h, eps
                ),
            )

        ok &= _run(
            f"forward 1D dtype={dtype} hidden=1152",
            lambda d=dtype: _check_forward(device, d, (1152,), 1152, eps),
        )
        ok &= _run(
            f"forward 3D dtype={dtype} hidden=1152 shape=(2,3,1152)",
            lambda d=dtype: _check_forward(device, d, (2, 3, 1152), 1152, eps),
        )
        ok &= _run(
            f"backward 3D dtype={dtype} hidden=1152 shape=(2,3,1152)",
            lambda d=dtype: _check_backward(device, d, (2, 3, 1152), 1152, eps),
        )
        ok &= _run(
            f"backward many rows dtype={dtype} hidden=1152 shape=(300,1152)",
            lambda d=dtype: _check_backward(device, d, (300, 1152), 1152, eps),
        )
        ok &= _run(
            f"non-contiguous dtype={dtype} hidden=1152",
            lambda d=dtype: _check_non_contiguous(device, d, 1152, eps),
        )
        ok &= _run(
            f"module dtype={dtype} hidden=1152",
            lambda d=dtype: _check_module(device, d, 1152, eps),
        )
        ok &= _run(
            f"zero rows dtype={dtype} hidden=1152",
            lambda d=dtype: _check_zero_rows(device, d, 1152, eps),
        )
        ok &= _run(
            f"small input dtype={dtype}",
            lambda d=dtype: _check_small_inputs(device, d, eps),
        )
        ok &= _run(
            f"non-contiguous weight dtype={dtype} hidden=1152",
            lambda d=dtype: _check_non_contiguous_weight(device, d, 1152, eps),
        )
        ok &= _run(
            f"shape mismatch dtype={dtype} hidden=1152",
            lambda d=dtype: _check_shape_mismatch(device, d, 1152, eps),
        )

    ok &= _run(
        "dtype promotion input=float16 weight=float32",
        lambda: _check_dtype_promotion(
            device, torch.float16, torch.float32, 1152, eps
        ),
    )
    ok &= _run(
        "dtype promotion input=bfloat16 weight=float32",
        lambda: _check_dtype_promotion(
            device, torch.bfloat16, torch.float32, 1152, eps
        ),
    )

    print()
    if ok:
        print("All tests passed.")
    else:
        print("Some tests FAILED.")
    return ok


def test_fused_rms_norm():
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("CUDA is required")
        except ImportError:
            print("SKIP: CUDA is required")
            return
    assert run_all_tests()


if __name__ == "__main__":
    import sys

    sys.exit(0 if run_all_tests() else 1)
