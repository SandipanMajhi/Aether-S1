"""Fused cross-entropy in Triton with online softmax and a fused gradient.

The forward pass computes per-row log-sum-exp in a single streaming pass over
the vocabulary and never materializes a softmax tensor. The backward pass
recomputes the softmax from the saved row max / sum ``exp`` and writes the
gradient directly. Losses are accumulated in fp32 regardless of the logits
dtype, and fp32 upcasting of the whole logits tensor (as done by the generic
PyTorch loss) is avoided.

This module also provides ``fused_linear_cross_entropy`` / 
``fused_linear_causal_lm_cross_entropy``, which fuse the output projection
(``hidden @ weight.T``) into the same pass and convert the logits buffer into
the softmax gradient in place. That avoids keeping separate logits and
gradient tensors, and the returned weight gradient composes with tied
embedding weights.

Run the built-in verification suite with:

    python -m aether_s1.fused_kernels.fused_crossentropy
    # or, from the repo root
    python src/aether_s1/fused_kernels/fused_crossentropy.py
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453


def _select_block(vocab_size):
    return min(4096, triton.next_power_of_2(vocab_size))


def _select_warps(block_size):
    if block_size < 128:
        return 1
    if block_size < 1024:
        return 4
    return 8


@triton.jit
def _cross_entropy_fwd_kernel(
    LOGITS,
    TARGETS,
    LOSS,
    ROW_MAX,
    ROW_SUMEXP,
    stride_logits_row,
    VOCAB_SIZE,
    IGNORE_INDEX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    LOG2E: tl.constexpr,
    LN2: tl.constexpr,
):
    row = tl.program_id(0)
    target = tl.load(TARGETS + row).to(tl.int64)
    valid = (target != IGNORE_INDEX) & (target >= 0) & (target < VOCAB_SIZE)

    offs = tl.arange(0, BLOCK_SIZE)
    base = LOGITS + row * stride_logits_row

    if valid:
        m = -float("inf")
        l = 0.0
        for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = off + offs
            mask = cols < VOCAB_SIZE
            x = tl.load(base + cols, mask=mask, other=-float("inf")).to(tl.float32)
            x = x * LOG2E
            m_new = tl.maximum(m, tl.max(x, axis=0))
            l = l * tl.exp2(m - m_new) + tl.sum(tl.exp2(x - m_new), axis=0)
            m = m_new

        x_target = tl.load(base + target).to(tl.float32) * LOG2E
        loss = (m + tl.log2(l) - x_target) * LN2

        tl.store(LOSS + row, loss)
        tl.store(ROW_MAX + row, m)
        tl.store(ROW_SUMEXP + row, l)
    else:
        tl.store(LOSS + row, 0.0)
        tl.store(ROW_MAX + row, 0.0)
        tl.store(ROW_SUMEXP + row, 1.0)


@triton.jit
def _cross_entropy_bwd_kernel(
    LOGITS,
    TARGETS,
    ROW_MAX,
    ROW_SUMEXP,
    DLOSS,
    DLOGITS,
    stride_logits_row,
    stride_dlogits_row,
    VOCAB_SIZE,
    IGNORE_INDEX: tl.constexpr,
    REDUCE_NONE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    LOG2E: tl.constexpr,
):
    row = tl.program_id(0)
    target = tl.load(TARGETS + row).to(tl.int64)
    valid = (target != IGNORE_INDEX) & (target >= 0) & (target < VOCAB_SIZE)

    offs = tl.arange(0, BLOCK_SIZE)
    in_base = LOGITS + row * stride_logits_row
    out_base = DLOGITS + row * stride_dlogits_row

    if valid:
        m = tl.load(ROW_MAX + row)
        l = tl.load(ROW_SUMEXP + row)
        if REDUCE_NONE:
            grad_scale = tl.load(DLOSS + row).to(tl.float32)
        else:
            grad_scale = tl.load(DLOSS).to(tl.float32)

        for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = off + offs
            mask = cols < VOCAB_SIZE
            x = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
            p = tl.exp2(x * LOG2E - m) / l
            one_hot = tl.where(cols == target, 1.0, 0.0)
            d = (p - one_hot) * grad_scale
            tl.store(out_base + cols, d, mask=mask)
    else:
        zero = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for off in range(0, VOCAB_SIZE, BLOCK_SIZE):
            cols = off + offs
            mask = cols < VOCAB_SIZE
            tl.store(out_base + cols, zero, mask=mask)


class _CrossEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, ignore_index, reduction):
        num_rows, vocab_size = logits.shape

        loss = torch.empty(num_rows, dtype=torch.float32, device=logits.device)
        row_max = torch.empty(num_rows, dtype=torch.float32, device=logits.device)
        row_sumexp = torch.empty(num_rows, dtype=torch.float32, device=logits.device)

        block_size = _select_block(vocab_size)
        _cross_entropy_fwd_kernel[(num_rows,)](
            logits,
            targets,
            loss,
            row_max,
            row_sumexp,
            logits.stride(0),
            vocab_size,
            IGNORE_INDEX=ignore_index,
            BLOCK_SIZE=block_size,
            LOG2E=_LOG2E,
            LN2=_LN2,
            num_warps=_select_warps(block_size),
        )

        num_valid = None
        if reduction == "sum":
            out = loss.sum()
        elif reduction == "mean":
            valid = (targets != ignore_index) & (targets >= 0) & (targets < vocab_size)
            num_valid = valid.sum()
            out = loss.sum() / num_valid.clamp_min(1)
        else:
            out = loss

        ctx.save_for_backward(logits, targets, row_max, row_sumexp)
        ctx.ignore_index = ignore_index
        ctx.reduction = reduction
        ctx.vocab_size = vocab_size
        ctx.num_valid = num_valid
        return out

    @staticmethod
    def backward(ctx, dloss):
        logits, targets, row_max, row_sumexp = ctx.saved_tensors

        if ctx.reduction == "mean":
            dloss = dloss / ctx.num_valid.clamp_min(1)
        dloss = dloss.contiguous().reshape(-1).to(torch.float32)

        grad = torch.empty_like(logits)
        vocab_size = ctx.vocab_size
        block_size = _select_block(vocab_size)
        _cross_entropy_bwd_kernel[(logits.shape[0],)](
            logits,
            targets,
            row_max,
            row_sumexp,
            dloss,
            grad,
            logits.stride(0),
            grad.stride(0),
            vocab_size,
            IGNORE_INDEX=ctx.ignore_index,
            REDUCE_NONE=ctx.reduction == "none",
            BLOCK_SIZE=block_size,
            LOG2E=_LOG2E,
            num_warps=_select_warps(block_size),
        )
        return grad, None, None, None


def fused_cross_entropy(logits, targets, ignore_index=-100, reduction="mean"):
    """Cross-entropy over the last dimension using a fused Triton kernel.

    ``logits`` has shape ``(..., vocab_size)`` and ``targets`` has shape
    ``(...,)``. Losses are returned in fp32.
    """
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"unsupported reduction: {reduction}")

    vocab_size = logits.shape[-1]
    if targets.shape != logits.shape[:-1]:
        raise ValueError(
            f"targets shape {tuple(targets.shape)} does not match "
            f"logits shape {tuple(logits.shape)}"
        )

    logits_2d = logits.reshape(-1, vocab_size)
    if not logits_2d.is_contiguous():
        logits_2d = logits_2d.contiguous()

    targets_flat = targets.reshape(-1)
    if targets_flat.dtype != torch.long:
        targets_flat = targets_flat.long()
    if not targets_flat.is_contiguous():
        targets_flat = targets_flat.contiguous()

    out = _CrossEntropyFunction.apply(
        logits_2d, targets_flat, int(ignore_index), reduction
    )
    if reduction == "none":
        return out.reshape(targets.shape)
    return out


def fused_causal_lm_cross_entropy(
    logits,
    labels=None,
    ignore_index=-100,
    reduction="mean",
    num_items_in_batch=None,
    shift_labels=None,
):
    """Causal-LM cross-entropy that shifts labels like ``ForCausalLMLoss``.

    ``logits`` has shape ``(batch, seq, vocab)`` and ``labels`` ``(batch, seq)``.
    The logits are flattened as a view, so the full logits tensor is not copied.
    """
    vocab_size = logits.shape[-1]

    if shift_labels is None:
        if labels is None:
            raise ValueError("either labels or shift_labels is required")
        labels = labels.to(logits.device)
        labels = F.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()

    shift_labels = shift_labels.reshape(-1)
    flat_logits = logits.reshape(-1, vocab_size)

    if num_items_in_batch is not None:
        loss = fused_cross_entropy(
            flat_logits, shift_labels, ignore_index=ignore_index, reduction="sum"
        )
        return loss / num_items_in_batch

    return fused_cross_entropy(
        flat_logits, shift_labels, ignore_index=ignore_index, reduction=reduction
    )


def fused_causal_lm_loss(
    logits,
    labels,
    vocab_size,
    num_items_in_batch=None,
    ignore_index=-100,
    shift_labels=None,
    **kwargs,
):
    """Drop-in replacement for ``transformers.loss.loss_utils.ForCausalLMLoss``."""
    label_smoothing = kwargs.pop("label_smoothing", 0.0)
    if label_smoothing:
        raise NotImplementedError("label_smoothing is not supported")
    return fused_causal_lm_cross_entropy(
        logits,
        labels,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        shift_labels=shift_labels,
    )


def _linear_no_autocast(x, weight, bias):
    with torch.autocast(device_type=x.device.type, enabled=False):
        return F.linear(x, weight, bias)


class _LinearCrossEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, ignore_index, reduction, need_grad):
        num_rows = hidden.shape[0]
        vocab_size = weight.shape[0]

        loss = torch.empty(num_rows, dtype=torch.float32, device=hidden.device)
        row_max = torch.empty(num_rows, dtype=torch.float32, device=hidden.device)
        row_sumexp = torch.empty(num_rows, dtype=torch.float32, device=hidden.device)

        logits = _linear_no_autocast(hidden, weight, bias)

        block_size = _select_block(vocab_size)
        warps = _select_warps(block_size)
        _cross_entropy_fwd_kernel[(num_rows,)](
            logits,
            targets,
            loss,
            row_max,
            row_sumexp,
            logits.stride(0),
            vocab_size,
            IGNORE_INDEX=ignore_index,
            BLOCK_SIZE=block_size,
            LOG2E=_LOG2E,
            LN2=_LN2,
            num_warps=warps,
        )

        if need_grad:
            unit = torch.ones(1, dtype=torch.float32, device=hidden.device)
            _cross_entropy_bwd_kernel[(num_rows,)](
                logits,
                targets,
                row_max,
                row_sumexp,
                unit,
                logits,
                logits.stride(0),
                logits.stride(0),
                vocab_size,
                IGNORE_INDEX=ignore_index,
                REDUCE_NONE=False,
                BLOCK_SIZE=block_size,
                LOG2E=_LOG2E,
                num_warps=warps,
            )
            ctx.save_for_backward(hidden, weight, logits)

        num_valid = None
        if reduction == "sum":
            out = loss.sum()
        elif reduction == "mean":
            valid = (targets != ignore_index) & (targets >= 0) & (targets < vocab_size)
            num_valid = valid.sum()
            out = loss.sum() / num_valid.clamp_min(1)
        else:
            out = loss

        ctx.need_grad = need_grad
        ctx.reduction = reduction
        ctx.num_valid = num_valid
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out

    @staticmethod
    def backward(ctx, dloss):
        if not ctx.need_grad:
            return (None,) * 7

        hidden, weight, grad = ctx.saved_tensors

        needs_hidden = ctx.needs_input_grad[0]
        needs_weight = ctx.needs_input_grad[1]
        needs_bias = ctx.needs_input_grad[2] and ctx.bias_dtype is not None

        d_hidden = None
        d_weight = None
        d_bias = None

        if ctx.reduction == "mean":
            scale = (dloss / ctx.num_valid.clamp_min(1)).to(grad.dtype)
        elif ctx.reduction == "sum":
            scale = dloss.to(grad.dtype)
        else:
            scale = None

        if scale is not None:
            if needs_hidden:
                d_hidden = (torch.matmul(grad, weight) * scale).to(hidden.dtype)
            if needs_weight:
                d_weight = (torch.matmul(grad.t(), hidden) * scale).to(weight.dtype)
            if needs_bias:
                d_bias = (grad.sum(dim=0) * scale).to(ctx.bias_dtype)
        else:
            dloss_vec = dloss.contiguous().reshape(-1).to(grad.dtype)
            if needs_hidden:
                d_hidden = (
                    torch.matmul(grad, weight) * dloss_vec[:, None]
                ).to(hidden.dtype)
            if needs_weight:
                d_weight = torch.matmul(
                    grad.t(), hidden * dloss_vec[:, None]
                ).to(weight.dtype)
            if needs_bias:
                d_bias = torch.matmul(dloss_vec, grad).to(ctx.bias_dtype)

        return d_hidden, d_weight, d_bias, None, None, None, None


def fused_linear_cross_entropy(
    hidden_states,
    weight,
    targets,
    bias=None,
    ignore_index=-100,
    reduction="mean",
):
    """Cross-entropy fused with the output projection ``hidden_states @ weight.T``.

    ``hidden_states`` has shape ``(..., hidden_size)``, ``weight`` is the shared
    ``(vocab_size, hidden_size)`` output/embedding matrix, and ``targets`` has
    shape ``(...,)``. The projection, log-sum-exp, and the softmax gradient are
    computed in one autograd function: the logits buffer is converted in place
    into the gradient, so only one ``(num_rows, vocab_size)`` buffer is alive
    instead of separate logits and gradient tensors. The returned weight
    gradient composes with tied embedding weights.
    """
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"unsupported reduction: {reduction}")

    hidden_size = hidden_states.shape[-1]
    if weight.shape[1] != hidden_size:
        raise ValueError(
            f"weight hidden dim {weight.shape[1]} does not match "
            f"hidden states {hidden_size}"
        )
    if targets.shape != hidden_states.shape[:-1]:
        raise ValueError(
            f"targets shape {tuple(targets.shape)} does not match "
            f"hidden states shape {tuple(hidden_states.shape)}"
        )

    hidden = hidden_states.contiguous()
    weight = weight.contiguous()
    if bias is not None:
        bias = bias.contiguous()

    if weight.dtype != hidden.dtype:
        weight = weight.to(hidden.dtype)
    if bias is not None and bias.dtype != hidden.dtype:
        bias = bias.to(hidden.dtype)

    hidden_2d = hidden.reshape(-1, hidden_size)
    targets_flat = targets.reshape(-1)
    if targets_flat.dtype != torch.long:
        targets_flat = targets_flat.long()
    if not targets_flat.is_contiguous():
        targets_flat = targets_flat.contiguous()

    need_grad = torch.is_grad_enabled() and (
        hidden.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    )

    out = _LinearCrossEntropyFunction.apply(
        hidden_2d, weight, bias, targets_flat, int(ignore_index), reduction, need_grad
    )
    if reduction == "none":
        return out.reshape(targets.shape)
    return out


def fused_linear_causal_lm_cross_entropy(
    hidden_states,
    weight,
    labels=None,
    bias=None,
    ignore_index=-100,
    reduction="mean",
    num_items_in_batch=None,
    shift_labels=None,
):
    """Causal-LM linear cross-entropy with the same label shift as HF."""
    hidden_size = hidden_states.shape[-1]

    if shift_labels is None:
        if labels is None:
            raise ValueError("either labels or shift_labels is required")
        labels = labels.to(hidden_states.device)
        labels = F.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()

    shift_labels = shift_labels.reshape(-1)
    flat_hidden = hidden_states.reshape(-1, hidden_size)

    if num_items_in_batch is not None:
        loss = fused_linear_cross_entropy(
            flat_hidden,
            weight,
            shift_labels,
            bias=bias,
            ignore_index=ignore_index,
            reduction="sum",
        )
        return loss / num_items_in_batch

    return fused_linear_cross_entropy(
        flat_hidden,
        weight,
        shift_labels,
        bias=bias,
        ignore_index=ignore_index,
        reduction=reduction,
    )


_TOLERANCES = {
    torch.float32: {"atol": 1e-4, "rtol": 1e-4},
    torch.float16: {"atol": 2e-2, "rtol": 2e-2},
    torch.bfloat16: {"atol": 1e-1, "rtol": 3e-2},
}


def _make_targets(num_rows, vocab_size, device, ignore_index, step=5):
    targets = torch.randint(0, vocab_size, (num_rows,), device=device)
    if vocab_size > 1 and num_rows >= step:
        targets[::step] = ignore_index
    return targets


def _assert_close(actual, expected, dtype):
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        check_dtype=False,
        **_TOLERANCES[dtype],
    )


def _check_forward(device, dtype, num_rows, vocab_size, reduction, ignore_index):
    logits = torch.randn(num_rows, vocab_size, device=device, dtype=dtype)
    targets = _make_targets(num_rows, vocab_size, device, ignore_index)

    out = fused_cross_entropy(
        logits, targets, ignore_index=ignore_index, reduction=reduction
    )
    ref = F.cross_entropy(
        logits, targets, ignore_index=ignore_index, reduction=reduction
    )

    assert out.shape == ref.shape, (out.shape, ref.shape)
    _assert_close(out, ref, dtype)


def _check_backward(device, dtype, num_rows, vocab_size, reduction, ignore_index):
    logits0 = torch.randn(num_rows, vocab_size, device=device, dtype=dtype)
    targets = _make_targets(num_rows, vocab_size, device, ignore_index)

    logits = logits0.detach().clone().requires_grad_(True)
    out = fused_cross_entropy(
        logits, targets, ignore_index=ignore_index, reduction=reduction
    )
    if reduction == "none":
        gout = torch.randn(out.shape, device=device, dtype=torch.float32)
    else:
        gout = torch.randn((), device=device, dtype=torch.float32)
    out.backward(gout)

    logits_ref = logits0.detach().clone().requires_grad_(True)
    ref = F.cross_entropy(
        logits_ref, targets, ignore_index=ignore_index, reduction=reduction
    )
    ref.backward(gout.to(ref.dtype))

    _assert_close(logits.grad, logits_ref.grad, dtype)


def _check_3d(device, dtype, ignore_index):
    batch, seq, vocab_size = 3, 11, 1152
    logits = torch.randn(batch, seq, vocab_size, device=device, dtype=dtype)
    targets = _make_targets(batch * seq, vocab_size, device, ignore_index).view(
        batch, seq
    )

    out = fused_cross_entropy(logits, targets, ignore_index=ignore_index)
    ref = F.cross_entropy(
        logits.reshape(-1, vocab_size), targets.reshape(-1), ignore_index=ignore_index
    )
    _assert_close(out, ref, dtype)

    l1 = logits.detach().clone().requires_grad_(True)
    fused_cross_entropy(l1, targets, ignore_index=ignore_index).backward()
    l2 = logits.detach().clone().requires_grad_(True)
    F.cross_entropy(
        l2.reshape(-1, vocab_size),
        targets.reshape(-1),
        ignore_index=ignore_index,
    ).backward()
    _assert_close(l1.grad, l2.grad, dtype)


def _check_causal_lm(device, dtype, ignore_index):
    batch, seq, vocab_size = 2, 16, 1152
    logits = torch.randn(batch, seq, vocab_size, device=device, dtype=dtype)
    labels = torch.randint(1, vocab_size, (batch, seq), device=device)
    labels[:, ::4] = ignore_index

    out = fused_causal_lm_cross_entropy(
        logits, labels, ignore_index=ignore_index, reduction="mean"
    )
    ref = F.cross_entropy(
        logits[:, :-1, :].contiguous().view(-1, vocab_size),
        labels[:, 1:].contiguous().view(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )
    _assert_close(out, ref, dtype)

    l1 = logits.detach().clone().requires_grad_(True)
    fused_causal_lm_cross_entropy(l1, labels, ignore_index=ignore_index).backward()
    l2 = logits.detach().clone().requires_grad_(True)
    F.cross_entropy(
        l2[:, :-1, :].contiguous().view(-1, vocab_size),
        labels[:, 1:].contiguous().view(-1),
        ignore_index=ignore_index,
        reduction="mean",
    ).backward()
    _assert_close(l1.grad, l2.grad, dtype)


def _check_num_items(device, dtype, ignore_index):
    batch, seq, vocab_size = 2, 9, 1152
    logits = torch.randn(batch, seq, vocab_size, device=device, dtype=dtype)
    labels = torch.randint(1, vocab_size, (batch, seq), device=device)
    labels[:, ::3] = ignore_index

    shift = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
    num_valid = (shift != ignore_index).sum()
    num_items = num_valid.to(torch.float32)

    out = fused_causal_lm_loss(
        logits, labels, vocab_size, num_items_in_batch=num_items,
        ignore_index=ignore_index,
    )
    ref = F.cross_entropy(
        logits.reshape(-1, vocab_size).float(),
        shift.reshape(-1),
        ignore_index=ignore_index,
        reduction="sum",
    ) / num_items
    _assert_close(out, ref, dtype)


def _check_all_ignored(device, dtype, ignore_index):
    logits = torch.randn(6, 64, device=device, dtype=dtype, requires_grad=True)
    targets = torch.full((6,), ignore_index, device=device, dtype=torch.long)

    out = fused_cross_entropy(logits, targets, ignore_index=ignore_index)
    assert out.item() == 0.0

    out.backward()
    assert torch.count_nonzero(logits.grad) == 0


def _check_vocab_one(device, dtype):
    logits = torch.randn(5, 1, device=device, dtype=dtype, requires_grad=True)
    targets = torch.zeros(5, device=device, dtype=torch.long)

    out = fused_cross_entropy(logits, targets)
    _assert_close(out, torch.zeros((), device=device), dtype)

    out.backward()
    assert torch.count_nonzero(logits.grad) == 0


def _check_non_contiguous(device, dtype):
    vocab_size, num_rows = 512, 7
    logits = torch.randn(vocab_size, num_rows, device=device, dtype=dtype).t()
    targets = torch.randint(0, vocab_size, (num_rows,), device=device)

    assert not logits.is_contiguous()
    out = fused_cross_entropy(logits, targets)
    ref = F.cross_entropy(logits, targets)
    _assert_close(out, ref, dtype)


def _linear_ref(hidden, weight, bias, targets, ignore_index, reduction):
    logits = F.linear(hidden, weight, bias)
    return F.cross_entropy(
        logits, targets, ignore_index=ignore_index, reduction=reduction
    )


def _check_linear_forward(
    device,
    dtype,
    num_rows,
    hidden_size,
    vocab_size,
    reduction,
    use_bias,
    ignore_index,
):
    hidden = torch.randn(num_rows, hidden_size, device=device, dtype=dtype)
    weight = torch.randn(vocab_size, hidden_size, device=device, dtype=dtype)
    bias = torch.randn(vocab_size, device=device, dtype=dtype) if use_bias else None
    targets = _make_targets(num_rows, vocab_size, device, ignore_index)

    out = fused_linear_cross_entropy(
        hidden,
        weight,
        targets,
        bias=bias,
        ignore_index=ignore_index,
        reduction=reduction,
    )
    ref = _linear_ref(hidden, weight, bias, targets, ignore_index, reduction)

    assert out.shape == ref.shape, (out.shape, ref.shape)
    _assert_close(out, ref, dtype)


def _check_linear_backward(
    device,
    dtype,
    num_rows,
    hidden_size,
    vocab_size,
    reduction,
    use_bias,
    ignore_index,
):
    hidden0 = torch.randn(num_rows, hidden_size, device=device, dtype=dtype)
    weight0 = torch.randn(vocab_size, hidden_size, device=device, dtype=dtype)
    bias0 = torch.randn(vocab_size, device=device, dtype=dtype) if use_bias else None
    targets = _make_targets(num_rows, vocab_size, device, ignore_index)

    hidden = hidden0.detach().clone().requires_grad_(True)
    weight = weight0.detach().clone().requires_grad_(True)
    bias = bias0.detach().clone().requires_grad_(True) if use_bias else None

    out = fused_linear_cross_entropy(
        hidden,
        weight,
        targets,
        bias=bias,
        ignore_index=ignore_index,
        reduction=reduction,
    )
    if reduction == "none":
        gout = torch.randn(out.shape, device=device, dtype=torch.float32)
    else:
        gout = torch.randn((), device=device, dtype=torch.float32)
    out.backward(gout)

    h_ref = hidden0.detach().clone().requires_grad_(True)
    w_ref = weight0.detach().clone().requires_grad_(True)
    b_ref = bias0.detach().clone().requires_grad_(True) if use_bias else None
    ref = _linear_ref(h_ref, w_ref, b_ref, targets, ignore_index, reduction)
    ref.backward(gout.to(ref.dtype))

    _assert_close(hidden.grad, h_ref.grad, dtype)
    _assert_close(weight.grad, w_ref.grad, dtype)
    if use_bias:
        _assert_close(bias.grad, b_ref.grad, dtype)


def _check_linear_tied(device, dtype, ignore_index):
    num_rows, hidden_size, vocab_size = 5, 32, 257
    token_ids = torch.randint(0, vocab_size, (num_rows,), device=device)
    targets = _make_targets(num_rows, vocab_size, device, ignore_index)

    weight = torch.randn(
        vocab_size, hidden_size, device=device, dtype=dtype, requires_grad=True
    )
    hidden = F.embedding(token_ids, weight)
    out = fused_linear_cross_entropy(
        hidden, weight, targets, ignore_index=ignore_index
    )
    out.backward()

    weight_ref = weight.detach().clone().requires_grad_(True)
    hidden_ref = F.embedding(token_ids, weight_ref)
    ref = _linear_ref(hidden_ref, weight_ref, None, targets, ignore_index, "mean")
    ref.backward()

    _assert_close(weight.grad, weight_ref.grad, dtype)


def _check_linear_causal(device, dtype, ignore_index):
    batch, seq, hidden_size, vocab_size = 2, 9, 32, 100
    hidden = torch.randn(batch, seq, hidden_size, device=device, dtype=dtype)
    weight = torch.randn(vocab_size, hidden_size, device=device, dtype=dtype)
    labels = torch.randint(1, vocab_size, (batch, seq), device=device)
    labels[:, ::3] = ignore_index

    out = fused_linear_causal_lm_cross_entropy(
        hidden, weight, labels, ignore_index=ignore_index
    )
    ref = F.cross_entropy(
        F.linear(hidden[:, :-1, :], weight).reshape(-1, vocab_size),
        labels[:, 1:].reshape(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )
    _assert_close(out, ref, dtype)

    h1 = hidden.detach().clone().requires_grad_(True)
    w1 = weight.detach().clone().requires_grad_(True)
    fused_linear_causal_lm_cross_entropy(
        h1, w1, labels, ignore_index=ignore_index
    ).backward()

    h2 = hidden.detach().clone().requires_grad_(True)
    w2 = weight.detach().clone().requires_grad_(True)
    F.cross_entropy(
        F.linear(h2[:, :-1, :], w2).reshape(-1, vocab_size),
        labels[:, 1:].reshape(-1),
        ignore_index=ignore_index,
        reduction="mean",
    ).backward()

    _assert_close(h1.grad, h2.grad, dtype)
    _assert_close(w1.grad, w2.grad, dtype)


def _check_linear_num_items(device, dtype, ignore_index):
    batch, seq, hidden_size, vocab_size = 2, 7, 32, 100
    hidden = torch.randn(batch, seq, hidden_size, device=device, dtype=dtype)
    weight = torch.randn(vocab_size, hidden_size, device=device, dtype=dtype)
    labels = torch.randint(1, vocab_size, (batch, seq), device=device)
    labels[:, ::2] = ignore_index

    shift = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
    num_items = (shift != ignore_index).sum().to(torch.float32)

    out = fused_linear_causal_lm_cross_entropy(
        hidden,
        weight,
        labels,
        ignore_index=ignore_index,
        num_items_in_batch=num_items,
    )
    ref = F.cross_entropy(
        F.linear(hidden.reshape(-1, hidden_size).float(), weight.float()),
        shift.reshape(-1),
        ignore_index=ignore_index,
        reduction="sum",
    ) / num_items.float()
    _assert_close(out, ref, dtype)


def _check_linear_non_contiguous(device, dtype):
    num_rows, hidden_size, vocab_size = 6, 32, 100
    hidden = torch.randn(hidden_size, num_rows, device=device, dtype=dtype).t()
    weight = torch.randn(vocab_size, hidden_size, device=device, dtype=dtype)
    targets = torch.randint(0, vocab_size, (num_rows,), device=device)

    assert not hidden.is_contiguous()
    out = fused_linear_cross_entropy(hidden, weight, targets)
    ref = _linear_ref(hidden, weight, None, targets, -100, "mean")
    _assert_close(out, ref, dtype)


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
    ignore_index = -100
    torch.manual_seed(0)

    ok = True
    dtypes = (torch.float32, torch.float16, torch.bfloat16)
    vocab_sizes = (1, 100, 1152, 32000)
    row_counts = (1, 33)
    reductions = ("none", "sum", "mean")

    for dtype in dtypes:
        for vocab_size in vocab_sizes:
            for num_rows in row_counts:
                for reduction in reductions:
                    ok &= _run(
                        f"forward dtype={dtype} rows={num_rows} "
                        f"vocab={vocab_size} reduction={reduction}",
                        lambda d=dtype, v=vocab_size, n=num_rows, r=reduction: (
                            _check_forward(device, d, n, v, r, ignore_index)
                        ),
                    )
                    ok &= _run(
                        f"backward dtype={dtype} rows={num_rows} "
                        f"vocab={vocab_size} reduction={reduction}",
                        lambda d=dtype, v=vocab_size, n=num_rows, r=reduction: (
                            _check_backward(device, d, n, v, r, ignore_index)
                        ),
                    )

        ok &= _run(
            f"3D logits dtype={dtype}",
            lambda d=dtype: _check_3d(device, d, ignore_index),
        )
        ok &= _run(
            f"causal LM dtype={dtype}",
            lambda d=dtype: _check_causal_lm(device, d, ignore_index),
        )
        ok &= _run(
            f"num_items_in_batch dtype={dtype}",
            lambda d=dtype: _check_num_items(device, d, ignore_index),
        )
        ok &= _run(
            f"all ignored dtype={dtype}",
            lambda d=dtype: _check_all_ignored(device, d, ignore_index),
        )
        ok &= _run(
            f"vocab=1 dtype={dtype}",
            lambda d=dtype: _check_vocab_one(device, d),
        )
        ok &= _run(
            f"non-contiguous dtype={dtype}",
            lambda d=dtype: _check_non_contiguous(device, d),
        )

        for hidden_size in (1, 32):
            for vocab_size in (1, 100, 1152):
                for num_rows in (1, 9):
                    for reduction in ("sum", "mean"):
                        for use_bias in (False, True):
                            ok &= _run(
                                f"linear fwd dtype={dtype} rows={num_rows} "
                                f"hidden={hidden_size} vocab={vocab_size} "
                                f"reduction={reduction} bias={use_bias}",
                                lambda d=dtype, n=num_rows, h=hidden_size,
                                v=vocab_size, r=reduction, b=use_bias: (
                                    _check_linear_forward(
                                        device, d, n, h, v, r, b, ignore_index
                                    )
                                ),
                            )
                            ok &= _run(
                                f"linear bwd dtype={dtype} rows={num_rows} "
                                f"hidden={hidden_size} vocab={vocab_size} "
                                f"reduction={reduction} bias={use_bias}",
                                lambda d=dtype, n=num_rows, h=hidden_size,
                                v=vocab_size, r=reduction, b=use_bias: (
                                    _check_linear_backward(
                                        device, d, n, h, v, r, b, ignore_index
                                    )
                                ),
                            )

        ok &= _run(
            f"linear reduction=none dtype={dtype}",
            lambda d=dtype: _check_linear_backward(
                device, d, 9, 32, 100, "none", False, ignore_index
            ),
        )
        ok &= _run(
            f"linear tied weights dtype={dtype}",
            lambda d=dtype: _check_linear_tied(device, d, ignore_index),
        )
        ok &= _run(
            f"linear causal LM dtype={dtype}",
            lambda d=dtype: _check_linear_causal(device, d, ignore_index),
        )
        ok &= _run(
            f"linear num_items dtype={dtype}",
            lambda d=dtype: _check_linear_num_items(device, d, ignore_index),
        )
        ok &= _run(
            f"linear non-contiguous dtype={dtype}",
            lambda d=dtype: _check_linear_non_contiguous(device, d),
        )

    print()
    if ok:
        print("All tests passed.")
    else:
        print("Some tests FAILED.")
    return ok


def test_fused_cross_entropy():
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
