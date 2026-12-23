"""Causal copy attention with linear saved state and no vocabulary projection."""

import torch
import triton
import triton.language as tl


@triton.jit
def _vectors(x, rows, valid):
    """Load one tile of contiguous 64-channel copy vectors."""
    offsets = rows[:, None] * 64 + tl.arange(0, 64)[None, :]
    return tl.load(x + offsets, valid[:, None], other=0.0)


@triton.jit
def _scores(q, k, i, j, length):
    """Apply the 1/sqrt(64) scale before excluding future and out-of-bounds keys."""
    scores = tl.dot(q, tl.trans(k), input_precision="ieee") * 0.125
    causal = (j[None, :] <= i[:, None]) & (j[None, :] < length)
    return tl.where(causal, scores, -float("inf"))


@triton.jit
def _forward(Q, K, Inputs, Targets, Sink, TargetProb, SinkProb, Max, InvSum,
             ib, it, tb, tt, length, block: tl.constexpr):
    """Stream the denominator and the matching numerator over each causal prefix."""
    # Schedule the longest prefixes first. Each program owns one block of queries.
    b = tl.program_id(1)
    start = (tl.num_programs(0) - 1 - tl.program_id(0)) * block
    i = start + tl.arange(0, block)
    rows = b * length + i
    valid = i < length
    q = _vectors(Q, rows, valid)
    target = tl.load(Targets + b * tb + i * tt, valid, other=-100)
    sink = tl.load(Sink + rows, valid, other=0.0)

    # The sink is the first softmax entry. Both sums use the same running maximum.
    maximum = sink
    total = tl.full((block,), 1.0, tl.float32)
    matched = tl.full((block,), 0.0, tl.float32)
    for col in range(0, start + block, block):
        j = col + tl.arange(0, block)
        k = _vectors(K, b * length + j, j < length)
        token = tl.load(Inputs + b * ib + j * it, j < length, other=0)
        scores = _scores(q, k, i, j, length)
        new_max = tl.maximum(maximum, tl.max(scores, axis=1))
        rescale = tl.exp(maximum - new_max)
        weights = tl.exp(scores - new_max[:, None])
        hits = target[:, None] == token[None, :]
        matched = matched * rescale + tl.sum(tl.where(hits, weights, 0.0), axis=1)
        total = total * rescale + tl.sum(weights, axis=1)
        maximum = new_max

    inv = 1.0 / total
    tl.store(TargetProb + rows, matched * inv, valid)
    tl.store(SinkProb + rows, tl.exp(sink - maximum) * inv, valid)
    if Max is not None:
        # Keep these separate: logsumexp would lose the correction for large maxima.
        tl.store(Max + rows, maximum, valid)
        tl.store(InvSum + rows, inv, valid)


@triton.jit
def _row_state(Targets, TargetProb, SinkProb, Max, InvSum, DT, DS,
               b, i, length, tb, tt, dtb, dtt, dsb, dst):
    """Recover each query's softmax normalization and upstream gradients."""
    rows = b * length + i
    valid = i < length
    target = tl.load(Targets + b * tb + i * tt, valid, other=-100)
    maximum = tl.load(Max + rows, valid, other=0.0)
    inv = tl.load(InvSum + rows, valid, other=0.0)
    pt = tl.load(TargetProb + rows, valid, other=0.0)
    ps = tl.load(SinkProb + rows, valid, other=0.0)
    dt = tl.load(DT + b * dtb + i * dtt, valid, other=0.0)
    ds = tl.load(DS + b * dsb + i * dst, valid, other=0.0)
    # Softmax Jacobian subtracts the probability-weighted mean upstream gradient.
    mean = dt * pt + ds * ps
    return target, maximum, inv, dt, mean, ps * (ds - mean)


@triton.jit
def _score_grad(q, k, i, j, length, token, target, maximum, inv, dt, mean):
    """Recompute a tile's probabilities rather than saving a quadratic attention matrix."""
    scores = _scores(q, k, i, j, length)
    p = tl.exp(scores - maximum[:, None]) * inv[:, None]
    hits = target[:, None] == token[None, :]
    return p * (tl.where(hits, dt[:, None], 0.0) - mean[:, None])


@triton.jit
def _backward(Q, K, Inputs, Targets, TargetProb, SinkProb, Max, InvSum, DT, DS,
              DX, DSink, ib, it, tb, tt, dtb, dtt, dsb, dst, length,
              block: tl.constexpr, query_grad: tl.constexpr):
    """Own either a query tile and its sink or a key tile, with no atomic gradient writes."""
    b = tl.program_id(1)
    lane = tl.arange(0, block)
    acc = tl.full((block, 64), 0.0, tl.float32)
    # Keep dscore and its matrix products in FP32 even with AMP: a scaled
    # intermediate may exceed FP16 range while the final gradient still fits.
    if query_grad:
        start = (tl.num_programs(0) - 1 - tl.program_id(0)) * block
        i = start + lane
        rows = b * length + i
        target, maximum, inv, dt, mean, dsink = _row_state(
            Targets, TargetProb, SinkProb, Max, InvSum, DT, DS,
            b, i, length, tb, tt, dtb, dtt, dsb, dst)
        if DSink is not None:
            tl.store(DSink + rows, dsink, i < length)
        if DX is not None:
            q = _vectors(Q, rows, i < length)
            for col in range(0, start + block, block):
                j = col + lane
                k = _vectors(K, b * length + j, j < length)
                token = tl.load(Inputs + b * ib + j * it, j < length, other=0)
                grad = _score_grad(q, k, i, j, length, token, target, maximum, inv, dt, mean)
                acc = tl.dot(grad, k.to(tl.float32), acc, input_precision="ieee")
    else:
        # One owner per key block: accumulate dscore.T @ Q over its causal suffix.
        start = tl.program_id(0) * block
        j = start + lane
        rows = b * length + j
        k = _vectors(K, rows, j < length)
        token = tl.load(Inputs + b * ib + j * it, j < length, other=0)
        for row in range(start, length, block):
            i = row + lane
            q = _vectors(Q, b * length + i, i < length)
            target, maximum, inv, dt, mean, _ = _row_state(
                Targets, TargetProb, SinkProb, Max, InvSum, DT, DS,
                b, i, length, tb, tt, dtb, dtt, dsb, dst)
            grad = _score_grad(q, k, i, j, length, token, target, maximum, inv, dt, mean)
            acc = tl.dot(tl.trans(grad), q.to(tl.float32), acc, input_precision="ieee")
    if DX is not None:
        offsets = rows[:, None] * 64 + tl.arange(0, 64)[None, :]
        tl.store(DX + offsets, acc * 0.125, (start + lane < length)[:, None])


class _CopyProbabilities(torch.autograd.Function):
    """Differentiate target and sink mass using only per-position saved state."""

    @staticmethod
    def forward(ctx, queries, keys, inputs, targets, sink_scores, save):
        """Return two FP32 probabilities per position, saving normalization only for backward."""
        batch, length = inputs.shape
        pt = torch.empty_like(sink_scores)
        ps = torch.empty_like(sink_scores)
        maximum = torch.empty_like(pt) if save else None
        inv = torch.empty_like(pt) if save else None
        block = 64
        with torch.cuda.device(queries.device):
            _forward[(triton.cdiv(length, block), batch)](
                queries, keys, inputs, targets, sink_scores, pt, ps, maximum, inv,
                *inputs.stride(), *targets.stride(), length, block, num_stages=2, enable_fp_fusion=True)
        if save:
            ctx.save_for_backward(queries, keys, inputs, targets, pt, ps, maximum, inv)
        return pt, ps

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dt, ds):
        """Propagate the two upstream gradients to queries, keys and scaled sink scores."""
        q, k, inputs, targets, pt, ps, maximum, inv = ctx.saved_tensors
        batch, length = inputs.shape
        dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
        dk = torch.empty_like(k) if ctx.needs_input_grad[1] else None
        dsink = torch.empty_like(ps) if ctx.needs_input_grad[4] else None
        block = 32
        grid = (triton.cdiv(length, block), batch)
        args = (q, k, inputs, targets, pt, ps, maximum, inv, dt, ds)
        strides = (*inputs.stride(), *targets.stride(), *dt.stride(), *ds.stride())
        with torch.cuda.device(q.device):
            if dq is not None or dsink is not None:
                _backward[grid](*args, dq, dsink, *strides, length, block, True, num_stages=2, enable_fp_fusion=True)
            if dk is not None:
                _backward[grid](*args, dk, None, *strides, length, block, False, num_stages=2, enable_fp_fusion=True)
        return dq, dk, None, None, dsink, None


def copy_probabilities(queries: torch.Tensor, keys: torch.Tensor, inputs: torch.Tensor,
                       targets: torch.Tensor, sink_scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 [B,T] target and sink mass for CUDA [B,T,64] queries and keys.

    Token IDs can be strided. The sink score is already scaled; only QK gets 1/8.
    """
    if queries.shape != (*inputs.shape, 64) or keys.shape != queries.shape:
        raise ValueError("copy queries and keys must have shape [batch, length, 64]")
    if targets.shape != inputs.shape or sink_scores.shape != inputs.shape:
        raise ValueError("copy inputs, targets and sink scores must have matching shapes")
    save = torch.is_grad_enabled() and (queries.requires_grad or keys.requires_grad or sink_scores.requires_grad)
    return _CopyProbabilities.apply(queries.contiguous(), keys.contiguous(), inputs, targets,
                                    sink_scores.contiguous(), save)
