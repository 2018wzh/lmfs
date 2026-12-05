import torch
import triton
import triton.language as tl


_WRAPPED_STRIDES = tl.constexpr(triton.__version__.startswith('3.1.'))


@triton.jit
def _stride(S: tl.constexpr, I: tl.constexpr):
    if _WRAPPED_STRIDES:
        return S.value[I]
    else:
        return S[I]


@triton.jit
def _tensor_offsets(batch, head, rows, cols, S: tl.constexpr):
    return (batch.to(tl.int64) * _stride(S, 0) + head.to(tl.int64) * _stride(S, 1)
            + rows[:, None].to(tl.int64) * _stride(S, 2) + cols[None, :].to(tl.int64) * _stride(S, 3))


@triton.jit
def _tile_coords(T: tl.constexpr, BLOCK: tl.constexpr):
    tiles: tl.constexpr = (T + BLOCK - 1) // BLOCK
    pid = tl.program_id(0)
    return (pid % tiles) * BLOCK, pid // tiles


@triton.jit
def _load_block(X, batch, head, rows, cols, T: tl.constexpr, D: tl.constexpr, S: tl.constexpr):
    return tl.load(X + _tensor_offsets(batch, head, rows, cols, S),
                   (rows[:, None] < T) & (cols[None, :] < D), other=0)


@triton.jit
def _load_doc_ids(DOC, batch, rows, T: tl.constexpr, S: tl.constexpr):
    offset = batch.to(tl.int64) * _stride(S, 0) + rows.to(tl.int64) * _stride(S, 1)
    return tl.load(DOC + offset, rows < T, other=0)


@triton.jit
def _causal_doc_mask(qi, ki, qdoc, kdoc, T: tl.constexpr, WINDOW: tl.constexpr):
    mask = (qi[:, None] < T) & (ki[None, :] < T) & (qi[:, None] >= ki[None, :])
    if WINDOW:
        mask &= qi[:, None] - ki[None, :] < WINDOW
    return mask & (qdoc[:, None] == kdoc[None, :])


@triton.jit
def _has_active_pairs(mask):
    return tl.sum(tl.sum(mask.to(tl.int32), 1), 0) != 0


@triton.jit
def _bf16_dot(a, b, acc):
    # BF16 operands execute on BF16 tensor cores with FP32 accumulation.
    return tl.dot(a, b, acc, input_precision='ieee', out_dtype=tl.float32)


@triton.jit
def _log2_weight(diff, SCALE: tl.constexpr):
    return (diff * (SCALE * 1.4426950408889634)).to(tl.float32)


@triton.jit
def _softmax_prob(score, mask, anchor, log_sum, SCALE: tl.constexpr):
    return tl.exp2(tl.where(
        mask, _log2_weight(score - anchor[:, None], SCALE) - log_sum[:, None], -float('inf'),
    ))


@triton.jit
def _score_grad(p, dp, delta, mask, SCALE: tl.constexpr):
    return tl.where(mask, (p * (dp - delta) * SCALE).to(tl.float32), 0.0)


@triton.jit
def attention_forward_kernel(Q, K, V, DOC, O, STATS,
                             T: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                             Q_S: tl.constexpr, K_S: tl.constexpr, V_S: tl.constexpr, DOC_S: tl.constexpr,
                             WINDOW: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr, BD: tl.constexpr):
    q0, bh = _tile_coords(T, BLOCK)
    batch, head = bh // H, bh % H
    arange = tl.arange(0, BLOCK)
    d = tl.arange(0, BD)
    qi = q0 + arange
    q = _load_block(Q, batch, head, qi, d, T, D, Q_S)
    qdoc = _load_doc_ids(DOC, batch, qi, T, DOC_S)
    row_max = tl.full((BLOCK,), -float('inf'), tl.float32)
    row_sum = tl.full((BLOCK,), 0, tl.float32)
    acc = tl.full((BLOCK, BD), 0, tl.float32)
    zero = tl.full((BLOCK, BLOCK), 0, tl.float32)
    begin = 0
    if WINDOW:
        begin = tl.maximum(0, (q0 - WINDOW + 1) // BLOCK * BLOCK)
    end = tl.minimum(T, q0 + BLOCK)
    for k0 in range(begin, end, BLOCK):
        ki = k0 + arange
        kdoc = _load_doc_ids(DOC, batch, ki, T, DOC_S)
        mask = _causal_doc_mask(qi, ki, qdoc, kdoc, T, WINDOW)
        if _has_active_pairs(mask):
            k = _load_block(K, batch, head, ki, d, T, D, K_S)
            score = tl.where(mask, _bf16_dot(q, tl.trans(k), zero), -float('inf'))
            next_max = tl.maximum(row_max, tl.max(score, 1))
            # Anchor in raw-score units so backward reproduces forward probabilities.
            shift = tl.where(next_max == -float('inf'), 0.0, next_max)
            alpha = tl.exp2(_log2_weight(row_max - shift, SCALE))
            p = tl.exp2(_log2_weight(score - shift[:, None], SCALE))
            row_sum = alpha * row_sum + tl.sum(p, 1)
            v = _load_block(V, batch, head, ki, d, T, D, V_S)
            acc = _bf16_dot(p.to(v.dtype), v, acc * alpha[:, None])
            row_max = next_max
    out_offset = _tensor_offsets(batch, head, qi, d, (T * H * D, D, H * D, 1))
    out = acc / tl.where(row_sum == 0.0, 1.0, row_sum)[:, None]
    tl.store(O + out_offset, out, (qi[:, None] < T) & (d[None, :] < D))
    stat = (bh.to(tl.int64) * T + qi) * 2
    tl.store(STATS + stat, row_max, qi < T)
    tl.store(STATS + stat + 1, tl.log2(row_sum), qi < T)


@triton.jit
def attention_delta_kernel(O, DY, DELTA, T: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                           DY_S: tl.constexpr, BLOCK: tl.constexpr, BD: tl.constexpr):
    q0, bh = _tile_coords(T, BLOCK)
    batch, head = bh // H, bh % H
    qi = q0 + tl.arange(0, BLOCK)
    d = tl.arange(0, BD)
    out = _load_block(O, batch, head, qi, d, T, D, (T * H * D, D, H * D, 1))
    dy = _load_block(DY, batch, head, qi, d, T, D, DY_S).to(tl.float32)
    tl.store(DELTA + bh.to(tl.int64) * T + qi, tl.sum(out * dy, 1), qi < T)


@triton.jit
def attention_dq_kernel(Q, K, V, DOC, DY, STATS, DELTA, DQ,
                        T: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                        Q_S: tl.constexpr, K_S: tl.constexpr, V_S: tl.constexpr, DOC_S: tl.constexpr,
                        WINDOW: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr, BD: tl.constexpr,
                        DY_S: tl.constexpr):
    q0, bh = _tile_coords(T, BLOCK)
    batch, head = bh // H, bh % H
    arange = tl.arange(0, BLOCK)
    d = tl.arange(0, BD)
    qi = q0 + arange
    dq = tl.full((BLOCK, BD), 0, tl.float32)
    q = _load_block(Q, batch, head, qi, d, T, D, Q_S)
    dy = _load_block(DY, batch, head, qi, d, T, D, DY_S).to(q.dtype)
    qdoc = _load_doc_ids(DOC, batch, qi, T, DOC_S)
    stat = bh.to(tl.int64) * T + qi
    anchor = tl.load(STATS + 2 * stat, qi < T, other=0.0)
    log_sum = tl.load(STATS + 2 * stat + 1, qi < T, other=0.0)
    delta = tl.load(DELTA + stat, qi < T, other=0.0)
    zero = tl.full((BLOCK, BLOCK), 0, tl.float32)
    begin = 0
    if WINDOW:
        begin = tl.maximum(0, (q0 - WINDOW + 1) // BLOCK * BLOCK)
    end = tl.minimum(T, q0 + BLOCK)
    for k0 in range(begin, end, BLOCK):
        ki = k0 + arange
        kdoc = _load_doc_ids(DOC, batch, ki, T, DOC_S)
        mask = _causal_doc_mask(qi, ki, qdoc, kdoc, T, WINDOW)
        if _has_active_pairs(mask):
            k = _load_block(K, batch, head, ki, d, T, D, K_S)
            v = _load_block(V, batch, head, ki, d, T, D, V_S)
            p = _softmax_prob(_bf16_dot(q, tl.trans(k), zero), mask, anchor, log_sum, SCALE)
            dp = _bf16_dot(dy, tl.trans(v.to(dy.dtype)), zero)
            ds = _score_grad(p, dp, delta[:, None], mask, SCALE)
            dq = _bf16_dot(ds.to(dy.dtype), k.to(dy.dtype), dq)
    out_offset = _tensor_offsets(batch, head, qi, d, (T * H * D, D, H * D, 1))
    tl.store(DQ + out_offset, dq, (qi[:, None] < T) & (d[None, :] < D))


@triton.jit
def attention_dkv_kernel(Q, K, V, DOC, DY, STATS, DELTA, DK, DV,
                         T: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                         Q_S: tl.constexpr, K_S: tl.constexpr, V_S: tl.constexpr, DOC_S: tl.constexpr,
                         WINDOW: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr, BD: tl.constexpr,
                         DY_S: tl.constexpr):
    k0, bh = _tile_coords(T, BLOCK)
    batch, head = bh // H, bh % H
    arange = tl.arange(0, BLOCK)
    d = tl.arange(0, BD)
    ki = k0 + arange
    k = _load_block(K, batch, head, ki, d, T, D, K_S)
    v = _load_block(V, batch, head, ki, d, T, D, V_S)
    kdoc = _load_doc_ids(DOC, batch, ki, T, DOC_S)
    dk = tl.full((BLOCK, BD), 0, tl.float32)
    dv = tl.full((BLOCK, BD), 0, tl.float32)
    zero = tl.full((BLOCK, BLOCK), 0, tl.float32)
    end = T
    if WINDOW:
        end = tl.minimum(T, k0 + BLOCK + WINDOW - 1)
    for q0 in range(k0, end, BLOCK):
        qi = q0 + arange
        qdoc = _load_doc_ids(DOC, batch, qi, T, DOC_S)
        mask = _causal_doc_mask(qi, ki, qdoc, kdoc, T, WINDOW)
        if _has_active_pairs(mask):
            q = _load_block(Q, batch, head, qi, d, T, D, Q_S)
            dy = _load_block(DY, batch, head, qi, d, T, D, DY_S).to(q.dtype)
            stat = bh.to(tl.int64) * T + qi
            anchor = tl.load(STATS + 2 * stat, qi < T, other=0.0)
            log_sum = tl.load(STATS + 2 * stat + 1, qi < T, other=0.0)
            # Match forward score contraction order, then transpose for [key, query] matmuls.
            p = tl.trans(_softmax_prob(_bf16_dot(q, tl.trans(k), zero), mask, anchor, log_sum, SCALE))
            dv = _bf16_dot(p.to(dy.dtype), dy, dv)
            delta = tl.load(DELTA + stat, qi < T, other=0.0)
            dp = _bf16_dot(v.to(dy.dtype), tl.trans(dy), zero)
            ds = _score_grad(p, dp, delta[None, :], tl.trans(mask), SCALE)
            dk = _bf16_dot(ds.to(dy.dtype), q.to(dy.dtype), dk)
    out_offset = _tensor_offsets(batch, head, ki, d, (T * H * D, D, H * D, 1))
    valid = (ki[:, None] < T) & (d[None, :] < D)
    tl.store(DK + out_offset, dk, valid)
    tl.store(DV + out_offset, dv, valid)


def _empty_token_major(like):
    # Token-major storage lets the output projection flatten heads as a view.
    b, h, t, d = like.shape
    return torch.empty((b, t, h, d), dtype=torch.float32, device=like.device).transpose(1, 2)


class _FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, docs, window):
        b, h, t, d = q.shape
        meta = {
            'T': t, 'D': d, 'H': h,
            'Q_S': q.stride(), 'K_S': k.stride(), 'V_S': v.stride(), 'DOC_S': docs.stride(),
            'WINDOW': window, 'SCALE': d ** -0.5,
            'BLOCK': 32, 'BD': max(16, 1 << (d - 1).bit_length()),
        }
        out = _empty_token_major(q)
        stats = torch.empty((b, h, t, 2), dtype=torch.float32, device=q.device)
        grid = (((t + 31) // 32) * b * h,)
        attention_forward_kernel[grid](q, k, v, docs, out, stats, **meta, num_warps=4, num_stages=1)
        ctx.save_for_backward(q, k, v, docs, out, stats)
        ctx.meta = meta
        return out

    @staticmethod
    def backward(ctx, dy):
        q, k, v, docs, out, stats = ctx.saved_tensors
        dq, dk, dv = _empty_token_major(q), _empty_token_major(k), _empty_token_major(v)
        b, h, t, _ = q.shape
        meta = ctx.meta
        grid = (((t + 31) // 32) * b * h,)
        dy_stride = dy.stride()
        delta = torch.empty((b, h, t), dtype=torch.float32, device=q.device)
        args = (q, k, v, docs, dy, stats, delta)
        # Softmax delta keeps FP32 dy; dQ/dKV cast dy to BF16 inside the kernels.
        attention_delta_kernel[grid](out, dy, delta, T=meta['T'], D=meta['D'], H=meta['H'],
                                     BLOCK=meta['BLOCK'], BD=meta['BD'], DY_S=dy_stride, num_warps=4, num_stages=1)
        attention_dq_kernel[grid](*args, dq, **meta, DY_S=dy_stride, num_warps=4, num_stages=1)
        attention_dkv_kernel[grid](*args, dk, dv, **meta, DY_S=dy_stride, num_warps=4, num_stages=1)
        return dq, dk, dv, None, None


def attention(q, k, v, docs, *, window):
    return _FlashAttention.apply(q, k, v, docs, window)


def continuous_segments(docs):
    changed = torch.empty_like(docs, dtype=torch.bool)
    changed[..., 0] = False
    torch.ne(docs[..., 1:], docs[..., :-1], out=changed[..., 1:])
    return changed.cumsum(dim=-1, dtype=torch.int32)
