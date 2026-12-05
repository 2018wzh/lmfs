"""Causal, document-isolated attention for the BF16 training path."""

from threading import Lock as _A3AttentionLock

import torch


_ATTENTION_JIT = None
_ATTENTION_JIT_LOCK = _A3AttentionLock()


def _a3_attention_jit():
    # Triton 3.1 resolves JIT names through the defining module, not a closure.
    global _ATTENTION_JIT, _a3_attn_tl, _a3_attn_matrix, _a3_attn_doc_rows, _a3_attn_offsets
    global _a3_attn_stride, _a3_attn_wrapped_strides
    global _a3_attn_mask, _a3_attn_has_pairs, _a3_attn_dot, _a3_attn_tile
    global _a3_attn_log_weight, _a3_attn_prob, _a3_attn_ds

    if _ATTENTION_JIT is not None:
        return _ATTENTION_JIT
    with _ATTENTION_JIT_LOCK:
        if _ATTENTION_JIT is not None:
            return _ATTENTION_JIT
        import triton
        import triton.language as _a3_attn_tl
        _a3_attn_wrapped_strides = _a3_attn_tl.constexpr(triton.__version__.startswith('3.1.'))

        @triton.jit
        def _a3_attn_stride(S: _a3_attn_tl.constexpr, I: _a3_attn_tl.constexpr):
            # Triton 3.1 passes a wrapped Python tuple; newer versions lower it as a tuple.
            if _a3_attn_wrapped_strides:
                return S.value[I]
            else:
                return S[I]

        @triton.jit
        def _a3_attn_offsets(batch, head, rows, cols, S: _a3_attn_tl.constexpr):
            return (batch.to(_a3_attn_tl.int64) * _a3_attn_stride(S, 0)
                    + head.to(_a3_attn_tl.int64) * _a3_attn_stride(S, 1)
                    + rows[:, None].to(_a3_attn_tl.int64) * _a3_attn_stride(S, 2)
                    + cols[None, :].to(_a3_attn_tl.int64) * _a3_attn_stride(S, 3))

        @triton.jit
        def _a3_attn_tile(T: _a3_attn_tl.constexpr, BLOCK: _a3_attn_tl.constexpr):
            tiles: _a3_attn_tl.constexpr = (T + BLOCK - 1) // BLOCK
            pid = _a3_attn_tl.program_id(0)
            return (pid % tiles) * BLOCK, pid // tiles

        @triton.jit
        def _a3_attn_matrix(X, batch, head, rows, cols, T: _a3_attn_tl.constexpr,
                            D: _a3_attn_tl.constexpr, S: _a3_attn_tl.constexpr):
            return _a3_attn_tl.load(X + _a3_attn_offsets(batch, head, rows, cols, S),
                                     (rows[:, None] < T) & (cols[None, :] < D), other=0)

        @triton.jit
        def _a3_attn_doc_rows(DOC, batch, rows, T: _a3_attn_tl.constexpr, S: _a3_attn_tl.constexpr):
            offsets = (batch.to(_a3_attn_tl.int64) * _a3_attn_stride(S, 0)
                       + rows.to(_a3_attn_tl.int64) * _a3_attn_stride(S, 1))
            return _a3_attn_tl.load(DOC + offsets, rows < T, other=0)

        @triton.jit
        def _a3_attn_mask(qi, ki, qdoc, kdoc, T: _a3_attn_tl.constexpr, WINDOW: _a3_attn_tl.constexpr):
            mask = (qi[:, None] < T) & (ki[None, :] < T)
            mask &= qi[:, None] >= ki[None, :]
            if WINDOW:
                mask &= qi[:, None] - ki[None, :] < WINDOW
            mask &= qdoc[:, None] == kdoc[None, :]
            return mask

        @triton.jit
        def _a3_attn_has_pairs(mask):
            return _a3_attn_tl.sum(_a3_attn_tl.sum(mask.to(_a3_attn_tl.int32), 1), 0) != 0

        @triton.jit
        def _a3_attn_dot(a, b, acc):
            return _a3_attn_tl.dot(a, b, acc, input_precision='ieee', out_dtype=_a3_attn_tl.float32)

        @triton.jit
        def _a3_attn_log_weight(diff, SCALE: _a3_attn_tl.constexpr):
            return (diff * (SCALE * 1.4426950408889634)).to(_a3_attn_tl.float32)

        @triton.jit
        def _a3_attn_prob(score, mask, anchor, log_sum, SCALE: _a3_attn_tl.constexpr):
            return _a3_attn_tl.exp2(_a3_attn_tl.where(
                mask, _a3_attn_log_weight(score - anchor[:, None], SCALE) - log_sum[:, None], -float('inf')))

        @triton.jit
        def _a3_attn_ds(p, dp, delta, mask, SCALE: _a3_attn_tl.constexpr):
            ds = p * (dp - delta)
            ds = (ds * SCALE).to(_a3_attn_tl.float32)
            return _a3_attn_tl.where(mask, ds, 0.)

        @triton.jit
        def _a3_attn_forward(Q, K, V, DOC, O, STATS,
                             T: _a3_attn_tl.constexpr, D: _a3_attn_tl.constexpr,
                             HQ: _a3_attn_tl.constexpr, HKV: _a3_attn_tl.constexpr,
                             Q_S: _a3_attn_tl.constexpr, K_S: _a3_attn_tl.constexpr,
                             V_S: _a3_attn_tl.constexpr, DOC_S: _a3_attn_tl.constexpr,
                             WINDOW: _a3_attn_tl.constexpr,
                             SCALE: _a3_attn_tl.constexpr,
                             BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr):
            q0, bh = _a3_attn_tile(T, BLOCK)
            batch, hq = bh // HQ, bh % HQ
            hkv = hq // (HQ // HKV)
            ar = _a3_attn_tl.arange(0, BLOCK)
            d = _a3_attn_tl.arange(0, BD)
            qi = q0 + ar
            q = _a3_attn_matrix(Q, batch, hq, qi, d, T, D, Q_S)
            qdoc = _a3_attn_doc_rows(DOC, batch, qi, T, DOC_S)
            row_max = _a3_attn_tl.full((BLOCK,), -float('inf'), _a3_attn_tl.float32)
            row_sum = _a3_attn_tl.full((BLOCK,), 0, _a3_attn_tl.float32)
            acc = _a3_attn_tl.full((BLOCK, BD), 0, _a3_attn_tl.float32)
            zero = _a3_attn_tl.full((BLOCK, BLOCK), 0, _a3_attn_tl.float32)
            begin = 0
            if WINDOW:
                begin = _a3_attn_tl.maximum(0, (q0 - WINDOW + 1) // BLOCK * BLOCK)
            end = _a3_attn_tl.minimum(T, q0 + BLOCK)
            for k0 in range(begin, end, BLOCK):
                ki = k0 + ar
                kdoc = _a3_attn_doc_rows(DOC, batch, ki, T, DOC_S)
                mask = _a3_attn_mask(qi, ki, qdoc, kdoc, T, WINDOW)
                if _a3_attn_has_pairs(mask):
                    k = _a3_attn_matrix(K, batch, hkv, ki, d, T, D, K_S)
                    score = _a3_attn_dot(q, _a3_attn_tl.trans(k), zero)
                    score = _a3_attn_tl.where(mask, score, -float('inf'))
                    next_max = _a3_attn_tl.maximum(row_max, _a3_attn_tl.max(score, 1))
                    # Keep the online softmax anchor in raw-score units.
                    shift = _a3_attn_tl.where(next_max == -float('inf'), 0., next_max)
                    alpha = _a3_attn_tl.exp2(_a3_attn_log_weight(row_max - shift, SCALE))
                    p = _a3_attn_tl.exp2(_a3_attn_log_weight(score - shift[:, None], SCALE))
                    row_sum = alpha * row_sum + _a3_attn_tl.sum(p, 1)
                    v = _a3_attn_matrix(V, batch, hkv, ki, d, T, D, V_S)
                    acc = _a3_attn_dot(p.to(v.dtype), v, acc * alpha[:, None])
                    row_max = next_max
            offsets = _a3_attn_offsets(batch, hq, qi, d, (T * HQ * D, D, HQ * D, 1))
            valid = (qi[:, None] < T) & (d[None, :] < D)
            o = acc / _a3_attn_tl.where(row_sum == 0., 1., row_sum)[:, None]
            _a3_attn_tl.store(O + offsets, o, valid)
            stat = (bh.to(_a3_attn_tl.int64) * T + qi) * 2
            _a3_attn_tl.store(STATS + stat, row_max, qi < T)
            _a3_attn_tl.store(STATS + stat + 1, _a3_attn_tl.log2(row_sum), qi < T)

        @triton.jit
        def _a3_attn_preprocess(O, DY, DELTA,
                                T: _a3_attn_tl.constexpr, D: _a3_attn_tl.constexpr, HQ: _a3_attn_tl.constexpr,
                                DY_S: _a3_attn_tl.constexpr,
                                BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr):
            q0, bh = _a3_attn_tile(T, BLOCK)
            batch, hq = bh // HQ, bh % HQ
            qi = q0 + _a3_attn_tl.arange(0, BLOCK)
            d = _a3_attn_tl.arange(0, BD)
            o = _a3_attn_matrix(O, batch, hq, qi, d, T, D, (T * HQ * D, D, HQ * D, 1))
            dy = _a3_attn_matrix(DY, batch, hq, qi, d, T, D, DY_S).to(_a3_attn_tl.float32)
            delta = _a3_attn_tl.sum(o * dy, 1)
            _a3_attn_tl.store(DELTA + bh.to(_a3_attn_tl.int64) * T + qi, delta, qi < T)

        @triton.jit
        def _a3_attn_dq(Q, K, V, DOC, DY, STATS, DELTA, DQ,
                        T: _a3_attn_tl.constexpr, D: _a3_attn_tl.constexpr,
                        HQ: _a3_attn_tl.constexpr, HKV: _a3_attn_tl.constexpr,
                        Q_S: _a3_attn_tl.constexpr, K_S: _a3_attn_tl.constexpr,
                        V_S: _a3_attn_tl.constexpr, DOC_S: _a3_attn_tl.constexpr,
                        WINDOW: _a3_attn_tl.constexpr,
                        SCALE: _a3_attn_tl.constexpr,
                        BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr,
                        DY_S: _a3_attn_tl.constexpr):
            q0, bh = _a3_attn_tile(T, BLOCK)
            batch, hq = bh // HQ, bh % HQ
            hkv = hq // (HQ // HKV)
            ar = _a3_attn_tl.arange(0, BLOCK)
            d = _a3_attn_tl.arange(0, BD)
            qi = q0 + ar
            dq = _a3_attn_tl.full((BLOCK, BD), 0, _a3_attn_tl.float32)
            q = _a3_attn_matrix(Q, batch, hq, qi, d, T, D, Q_S)
            dy = _a3_attn_matrix(DY, batch, hq, qi, d, T, D, DY_S)
            dy = dy.to(q.dtype)
            qdoc = _a3_attn_doc_rows(DOC, batch, qi, T, DOC_S)
            stat = bh.to(_a3_attn_tl.int64) * T + qi
            anchor = _a3_attn_tl.load(STATS + 2 * stat, qi < T, other=0.)
            log_sum = _a3_attn_tl.load(STATS + 2 * stat + 1, qi < T, other=0.)
            delta = _a3_attn_tl.load(DELTA + stat, qi < T, other=0.)
            zero = _a3_attn_tl.full((BLOCK, BLOCK), 0, _a3_attn_tl.float32)
            begin = 0
            if WINDOW:
                begin = _a3_attn_tl.maximum(0, (q0 - WINDOW + 1) // BLOCK * BLOCK)
            end = _a3_attn_tl.minimum(T, q0 + BLOCK)
            for k0 in range(begin, end, BLOCK):
                ki = k0 + ar
                kdoc = _a3_attn_doc_rows(DOC, batch, ki, T, DOC_S)
                mask = _a3_attn_mask(qi, ki, qdoc, kdoc, T, WINDOW)
                if _a3_attn_has_pairs(mask):
                    k = _a3_attn_matrix(K, batch, hkv, ki, d, T, D, K_S)
                    v = _a3_attn_matrix(V, batch, hkv, ki, d, T, D, V_S)
                    score = _a3_attn_dot(q, _a3_attn_tl.trans(k), zero)
                    p = _a3_attn_prob(score, mask, anchor, log_sum, SCALE)
                    dp = _a3_attn_dot(dy, _a3_attn_tl.trans(v.to(dy.dtype)), zero)
                    ds = _a3_attn_ds(p, dp, delta[:, None], mask, SCALE)
                    dq = _a3_attn_dot(ds.to(dy.dtype), k.to(dy.dtype), dq)
            offsets = _a3_attn_offsets(batch, hq, qi, d, (T * HQ * D, D, HQ * D, 1))
            _a3_attn_tl.store(DQ + offsets, dq, (qi[:, None] < T) & (d[None, :] < D))

        @triton.jit
        def _a3_attn_dkv(Q, K, V, DOC, DY, STATS, DELTA, DK, DV,
                         T: _a3_attn_tl.constexpr, D: _a3_attn_tl.constexpr,
                         HQ: _a3_attn_tl.constexpr, HKV: _a3_attn_tl.constexpr,
                         Q_S: _a3_attn_tl.constexpr, K_S: _a3_attn_tl.constexpr,
                         V_S: _a3_attn_tl.constexpr, DOC_S: _a3_attn_tl.constexpr,
                         WINDOW: _a3_attn_tl.constexpr,
                         SCALE: _a3_attn_tl.constexpr,
                         BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr,
                         DY_S: _a3_attn_tl.constexpr):
            k0, bhkv = _a3_attn_tile(T, BLOCK)
            batch, hkv = bhkv // HKV, bhkv % HKV
            ar = _a3_attn_tl.arange(0, BLOCK)
            d = _a3_attn_tl.arange(0, BD)
            ki = k0 + ar
            k = _a3_attn_matrix(K, batch, hkv, ki, d, T, D, K_S)
            v = _a3_attn_matrix(V, batch, hkv, ki, d, T, D, V_S)
            kdoc = _a3_attn_doc_rows(DOC, batch, ki, T, DOC_S)
            dk = _a3_attn_tl.full((BLOCK, BD), 0, _a3_attn_tl.float32)
            dv = _a3_attn_tl.full((BLOCK, BD), 0, _a3_attn_tl.float32)
            zero = _a3_attn_tl.full((BLOCK, BLOCK), 0, _a3_attn_tl.float32)
            begin = k0
            end = T
            if WINDOW:
                end = _a3_attn_tl.minimum(T, k0 + BLOCK + WINDOW - 1)
            # One CTA owns a complete KV tile. Visit its sharing Q heads in fixed order.
            for q0 in range(begin, end, BLOCK):
                qi = q0 + ar
                qdoc = _a3_attn_doc_rows(DOC, batch, qi, T, DOC_S)
                mask = _a3_attn_mask(qi, ki, qdoc, kdoc, T, WINDOW)
                if _a3_attn_has_pairs(mask):
                    for share in range(HQ // HKV):
                        hq = hkv * (HQ // HKV) + share
                        q = _a3_attn_matrix(Q, batch, hq, qi, d, T, D, Q_S)
                        dy = _a3_attn_matrix(DY, batch, hq, qi, d, T, D, DY_S)
                        dy = dy.to(q.dtype)
                        stat = (batch.to(_a3_attn_tl.int64) * HQ + hq) * T + qi
                        anchor = _a3_attn_tl.load(STATS + 2 * stat, qi < T, other=0.)
                        log_sum = _a3_attn_tl.load(STATS + 2 * stat + 1, qi < T, other=0.)
                        # Match the forward score dot order, then contract in [key, query] layout.
                        score = _a3_attn_dot(q, _a3_attn_tl.trans(k), zero)
                        p = _a3_attn_tl.trans(_a3_attn_prob(score, mask, anchor, log_sum, SCALE))
                        dv = _a3_attn_dot(p.to(dy.dtype), dy, dv)
                        delta = _a3_attn_tl.load(DELTA + stat, qi < T, other=0.)
                        dp = _a3_attn_dot(v.to(dy.dtype), _a3_attn_tl.trans(dy), zero)
                        ds = _a3_attn_ds(p, dp, delta[None, :], _a3_attn_tl.trans(mask), SCALE)
                        dk = _a3_attn_dot(ds.to(dy.dtype), q.to(dy.dtype), dk)
            offsets = _a3_attn_offsets(batch, hkv, ki, d, (T * HKV * D, D, HKV * D, 1))
            valid = (ki[:, None] < T) & (d[None, :] < D)
            _a3_attn_tl.store(DK + offsets, dk, valid)
            _a3_attn_tl.store(DV + offsets, dv, valid)

        _ATTENTION_JIT = _a3_attn_forward, _a3_attn_preprocess, _a3_attn_dq, _a3_attn_dkv
        return _ATTENTION_JIT


def _attention_empty(like):
    # Token-major storage lets the output projection flatten heads as a view.
    batch, heads, tokens, dim = like.shape
    return torch.empty((batch, tokens, heads, dim), dtype=torch.float32, device=like.device).transpose(1, 2)


class _Flash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, docs, window):
        batch, hq, tokens, d = q.shape
        hkv = k.shape[1]
        meta = dict(T=tokens, D=d, HQ=hq, HKV=hkv, Q_S=q.stride(), K_S=k.stride(), V_S=v.stride(),
                    DOC_S=docs.stride(), WINDOW=window, SCALE=d ** -0.5,
                    BLOCK=32, BD=max(16, 1 << (d - 1).bit_length()))
        forward, _, _, _ = _a3_attention_jit()
        out = _attention_empty(q)
        stats = torch.empty((batch, hq, tokens, 2), dtype=torch.float32, device=q.device)
        grid = (((tokens + 31) // 32) * batch * hq,)
        with torch.cuda.device(q.device):
            forward[grid](q, k, v, docs, out, stats, **meta, num_warps=4, num_stages=1)
        ctx.save_for_backward(q, k, v, docs, out, stats)
        ctx.meta = meta
        return out

    @staticmethod
    def backward(ctx, dy):
        q, k, v, docs, out, stats = ctx.saved_tensors
        _, preprocess, d_q, d_kv = _a3_attention_jit()
        dq, dk, dv = _attention_empty(q), _attention_empty(k), _attention_empty(v)
        batch, hq, tokens, _ = q.shape
        meta = ctx.meta
        n_tiles = (tokens + 31) // 32
        q_grid = (n_tiles * batch * hq,)
        dy_stride = dy.stride()
        launch = dict(num_warps=4, num_stages=1)
        delta = torch.empty((batch, hq, tokens), dtype=torch.float32, device=q.device)
        pre_meta = {name: meta[name] for name in ('T', 'D', 'HQ', 'BLOCK', 'BD')}
        args = (q, k, v, docs, dy, stats, delta)
        with torch.cuda.device(q.device):
            # Delta uses the full FP32 upstream gradient; dQ/dKV round it to QKV dtype.
            preprocess[q_grid](out, dy, delta, **pre_meta, DY_S=dy_stride, **launch)
            d_q[q_grid](*args, dq, **meta, DY_S=dy_stride, **launch)
            d_kv[(n_tiles * batch * k.shape[1],)](*args, dk, dv, **meta, DY_S=dy_stride, **launch)
        return dq, dk, dv, None, None


def attention(q, k, v, docs, *, window):
    """Causal [B,H,T,D] attention over precomputed contiguous document runs."""
    if q.is_cuda:
        return _Flash.apply(q, k, v, docs, window)
    b, hq, t, d = q.shape
    hk = k.shape[1]
    groups = hq // hk
    q = q.reshape(b, hk, groups, t, d)
    scale = d ** -0.5
    positions = torch.arange(t, device=q.device)
    out = []
    for start in range(0, t, 128):
        end = min(start + 128, t)
        begin_k = max(0, start + 1 - window) if window else 0
        delta = positions[start:end, None] - positions[None, begin_k:end]
        keep = delta >= 0
        if window:
            keep &= delta < window
        keep = (keep & (docs[:, start:end, None] == docs[:, None, begin_k:end]))[:, None, None]
        scores = torch.einsum('bhgtd,bhsd->bhgts', q[..., start:end, :], k[..., begin_k:end, :]) * scale
        scores = scores.float().masked_fill(~keep, -torch.inf)
        p = (scores - scores.amax(-1, keepdim=True)).exp()
        p = (p / p.sum(-1, keepdim=True)).to(v.dtype)
        out.append(torch.einsum('bhgts,bhsd->bhgtd', p, v[..., begin_k:end, :]))
    result = out[0] if len(out) == 1 else torch.cat(out, dim=-2)
    return result.reshape(b, hq, t, d)


def continuous_segments(docs):
    """Turn integer document labels into IDs for consecutive runs along time."""
    changed = torch.empty_like(docs, dtype=torch.bool)
    changed[..., 0] = False
    torch.ne(docs[..., 1:], docs[..., :-1], out=changed[..., 1:])
    return changed.cumsum(dim=-1, dtype=torch.int32)
