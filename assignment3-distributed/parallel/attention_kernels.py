import math
from threading import Lock as _A3AttentionLock


_ATTENTION_JIT = None
_ATTENTION_JIT_LOCK = _A3AttentionLock()


def _a3_attention_jit():
    # Triton 3.1 resolves JIT names through the defining module, not a closure.
    global _ATTENTION_JIT, _a3_attn_tl, _a3_attn_matrix, _a3_attn_doc_rows
    global _a3_attn_mask, _a3_attn_has_pairs, _a3_attn_dot

    if _ATTENTION_JIT is not None:
        return _ATTENTION_JIT
    with _ATTENTION_JIT_LOCK:
        if _ATTENTION_JIT is not None:
            return _ATTENTION_JIT
        import triton
        import triton.language as _a3_attn_tl

        @triton.jit
        def _a3_attn_matrix(X, batch, head, rows, cols, T: _a3_attn_tl.constexpr,
                            D: _a3_attn_tl.constexpr, S: _a3_attn_tl.constexpr):
            base = X + batch.to(_a3_attn_tl.int64) * S.value[0] + head.to(_a3_attn_tl.int64) * S.value[1]
            return _a3_attn_tl.load(
                base + rows[:, None].to(_a3_attn_tl.int64) * S.value[2] + cols[None, :] * S.value[3],
                (rows[:, None] < T) & (cols[None, :] < D), other=0,
            )

        @triton.jit
        def _a3_attn_doc_rows(DOC, batch, rows, T: _a3_attn_tl.constexpr,
                              S: _a3_attn_tl.constexpr, HAS_DOC: _a3_attn_tl.constexpr):
            if HAS_DOC:
                offsets = batch.to(_a3_attn_tl.int64) * S.value[0] + rows.to(_a3_attn_tl.int64) * S.value[1]
                doc = _a3_attn_tl.load(DOC + offsets, rows < T, other=0)
            else:
                doc = 0
            return doc

        @triton.jit
        def _a3_attn_mask(qi, ki, qdoc, kdoc, T: _a3_attn_tl.constexpr,
                          CAUSAL: _a3_attn_tl.constexpr, WINDOW: _a3_attn_tl.constexpr,
                          HAS_DOC: _a3_attn_tl.constexpr):
            mask = (qi[:, None] < T) & (ki[None, :] < T)
            if CAUSAL:
                mask &= qi[:, None] >= ki[None, :]
            if WINDOW:
                mask &= qi[:, None] - ki[None, :] < WINDOW
            if HAS_DOC:
                mask &= qdoc[:, None] == kdoc[None, :]
            return mask

        @triton.jit
        def _a3_attn_has_pairs(mask, HAS_DOC: _a3_attn_tl.constexpr):
            if HAS_DOC:
                active = _a3_attn_tl.sum(_a3_attn_tl.sum(mask.to(_a3_attn_tl.int32), 1), 0) != 0
            else:
                active = True
            return active

        @triton.jit
        def _a3_attn_dot(a, b, acc, PRECISION: _a3_attn_tl.constexpr):
            return _a3_attn_tl.dot(a, b, acc, input_precision=PRECISION, out_dtype=_a3_attn_tl.float32)

        @triton.jit
        def _a3_attn_forward(Q, K, V, DOC, O, LSE,
                             T: _a3_attn_tl.constexpr, D: _a3_attn_tl.constexpr,
                             HQ: _a3_attn_tl.constexpr, HKV: _a3_attn_tl.constexpr,
                             Q_S: _a3_attn_tl.constexpr, K_S: _a3_attn_tl.constexpr,
                             V_S: _a3_attn_tl.constexpr, DOC_S: _a3_attn_tl.constexpr,
                             CAUSAL: _a3_attn_tl.constexpr, WINDOW: _a3_attn_tl.constexpr,
                             HAS_DOC: _a3_attn_tl.constexpr, SCALE: _a3_attn_tl.constexpr,
                             PRECISION: _a3_attn_tl.constexpr,
                             BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr):
            q0 = _a3_attn_tl.program_id(0) * BLOCK
            bh = _a3_attn_tl.program_id(1)
            batch, hq = bh // HQ, bh % HQ
            hkv = hq // (HQ // HKV)
            ar = _a3_attn_tl.arange(0, BLOCK)
            d = _a3_attn_tl.arange(0, BD)
            qi = q0 + ar
            q = _a3_attn_matrix(Q, batch, hq, qi, d, T, D, Q_S)
            qdoc = _a3_attn_doc_rows(DOC, batch, qi, T, DOC_S, HAS_DOC)
            row_max = _a3_attn_tl.full((BLOCK,), -float('inf'), _a3_attn_tl.float32)
            row_sum = _a3_attn_tl.full((BLOCK,), 0, _a3_attn_tl.float32)
            acc = _a3_attn_tl.full((BLOCK, BD), 0, _a3_attn_tl.float32)
            begin = 0
            end = T
            if WINDOW:
                begin = _a3_attn_tl.maximum(0, (q0 - WINDOW + 1) // BLOCK * BLOCK)
            if CAUSAL:
                end = _a3_attn_tl.minimum(T, q0 + BLOCK)
            for k0 in range(begin, end, BLOCK):
                ki = k0 + ar
                kdoc = _a3_attn_doc_rows(DOC, batch, ki, T, DOC_S, HAS_DOC)
                mask = _a3_attn_mask(qi, ki, qdoc, kdoc, T, CAUSAL, WINDOW, HAS_DOC)
                if _a3_attn_has_pairs(mask, HAS_DOC):
                    k = _a3_attn_matrix(K, batch, hkv, ki, d, T, D, K_S)
                    score = _a3_attn_dot(q, _a3_attn_tl.trans(k),
                                         _a3_attn_tl.full((BLOCK, BLOCK), 0, _a3_attn_tl.float32), PRECISION)
                    score *= SCALE * 1.4426950408889634
                    score = _a3_attn_tl.where(mask, score, -float('inf'))
                    next_max = _a3_attn_tl.maximum(row_max, _a3_attn_tl.max(score, 1))
                    # This tile may leave some rows entirely masked.
                    shift = _a3_attn_tl.where(next_max == -float('inf'), 0., next_max)
                    alpha = _a3_attn_tl.exp2(row_max - shift)
                    p = _a3_attn_tl.exp2(score - shift[:, None])
                    row_sum = alpha * row_sum + _a3_attn_tl.sum(p, 1)
                    v = _a3_attn_matrix(V, batch, hkv, ki, d, T, D, V_S)
                    acc = _a3_attn_dot(p.to(v.dtype), v, acc * alpha[:, None], PRECISION)
                    row_max = next_max
            o_base = O + (batch.to(_a3_attn_tl.int64) * T * HQ + hq) * D
            valid = (qi[:, None] < T) & (d[None, :] < D)
            o = acc / _a3_attn_tl.where(row_sum == 0., 1., row_sum)[:, None]
            _a3_attn_tl.store(o_base + qi[:, None] * (HQ * D) + d[None, :], o, valid)
            # Save log2(sum(exp(score))) to reconstruct P with exp2 in backward.
            _a3_attn_tl.store(LSE + bh.to(_a3_attn_tl.int64) * T + qi, row_max + _a3_attn_tl.log2(row_sum), qi < T)

        @triton.jit
        def _a3_attn_preprocess(O, DY, DELTA,
                                T: _a3_attn_tl.constexpr, D: _a3_attn_tl.constexpr, HQ: _a3_attn_tl.constexpr,
                                DY_S: _a3_attn_tl.constexpr,
                                BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr):
            bh = _a3_attn_tl.program_id(1)
            batch, hq = bh // HQ, bh % HQ
            qi = _a3_attn_tl.program_id(0) * BLOCK + _a3_attn_tl.arange(0, BLOCK)
            d = _a3_attn_tl.arange(0, BD)
            o = _a3_attn_matrix(O, batch, hq, qi, d, T, D, (T * HQ * D, D, HQ * D, 1))
            dy = _a3_attn_matrix(DY, batch, hq, qi, d, T, D, DY_S).to(_a3_attn_tl.float32)
            delta = _a3_attn_tl.sum(o * dy, 1)
            _a3_attn_tl.store(DELTA + bh.to(_a3_attn_tl.int64) * T + qi, delta, qi < T)

        @triton.jit
        def _a3_attn_dq(Q, K, V, DOC, DY, LSE, DELTA, DQ,
                        T: _a3_attn_tl.constexpr, D: _a3_attn_tl.constexpr,
                        HQ: _a3_attn_tl.constexpr, HKV: _a3_attn_tl.constexpr,
                        Q_S: _a3_attn_tl.constexpr, K_S: _a3_attn_tl.constexpr,
                        V_S: _a3_attn_tl.constexpr, DOC_S: _a3_attn_tl.constexpr,
                        CAUSAL: _a3_attn_tl.constexpr, WINDOW: _a3_attn_tl.constexpr,
                        HAS_DOC: _a3_attn_tl.constexpr, SCALE: _a3_attn_tl.constexpr,
                        PRECISION: _a3_attn_tl.constexpr,
                        BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr,
                        DY_S: _a3_attn_tl.constexpr):
            q0 = _a3_attn_tl.program_id(0) * BLOCK
            bh = _a3_attn_tl.program_id(1)
            batch, hq = bh // HQ, bh % HQ
            hkv = hq // (HQ // HKV)
            ar = _a3_attn_tl.arange(0, BLOCK)
            d = _a3_attn_tl.arange(0, BD)
            qi = q0 + ar
            q = _a3_attn_matrix(Q, batch, hq, qi, d, T, D, Q_S)
            dy = _a3_attn_matrix(DY, batch, hq, qi, d, T, D, DY_S).to(q.dtype)
            qdoc = _a3_attn_doc_rows(DOC, batch, qi, T, DOC_S, HAS_DOC)
            stat = bh.to(_a3_attn_tl.int64) * T + qi
            lse = _a3_attn_tl.load(LSE + stat, qi < T, other=0.)
            delta = _a3_attn_tl.load(DELTA + stat, qi < T, other=0.)
            dq = _a3_attn_tl.full((BLOCK, BD), 0, _a3_attn_tl.float32)
            zero = _a3_attn_tl.full((BLOCK, BLOCK), 0, _a3_attn_tl.float32)
            begin = 0
            end = T
            if WINDOW:
                begin = _a3_attn_tl.maximum(0, (q0 - WINDOW + 1) // BLOCK * BLOCK)
            if CAUSAL:
                end = _a3_attn_tl.minimum(T, q0 + BLOCK)
            for k0 in range(begin, end, BLOCK):
                ki = k0 + ar
                kdoc = _a3_attn_doc_rows(DOC, batch, ki, T, DOC_S, HAS_DOC)
                mask = _a3_attn_mask(qi, ki, qdoc, kdoc, T, CAUSAL, WINDOW, HAS_DOC)
                if _a3_attn_has_pairs(mask, HAS_DOC):
                    k = _a3_attn_matrix(K, batch, hkv, ki, d, T, D, K_S)
                    v = _a3_attn_matrix(V, batch, hkv, ki, d, T, D, V_S)
                    score = _a3_attn_dot(q, _a3_attn_tl.trans(k), zero, PRECISION) * (SCALE * 1.4426950408889634)
                    p = _a3_attn_tl.exp2(_a3_attn_tl.where(mask, score - lse[:, None], -float('inf')))
                    dp = _a3_attn_dot(dy, _a3_attn_tl.trans(v), zero, PRECISION)
                    ds = _a3_attn_tl.where(mask, p * (dp - delta[:, None]) * SCALE, 0.)
                    dq = _a3_attn_dot(ds.to(k.dtype), k, dq, PRECISION)
            base = DQ + (batch.to(_a3_attn_tl.int64) * T * HQ + hq) * D
            _a3_attn_tl.store(base + qi[:, None] * (HQ * D) + d[None, :], dq, (qi[:, None] < T) & (d[None, :] < D))

        @triton.jit
        def _a3_attn_dkv(Q, K, V, DOC, DY, LSE, DELTA, DK, DV,
                         T: _a3_attn_tl.constexpr, D: _a3_attn_tl.constexpr,
                         HQ: _a3_attn_tl.constexpr, HKV: _a3_attn_tl.constexpr,
                         Q_S: _a3_attn_tl.constexpr, K_S: _a3_attn_tl.constexpr,
                         V_S: _a3_attn_tl.constexpr, DOC_S: _a3_attn_tl.constexpr,
                         CAUSAL: _a3_attn_tl.constexpr, WINDOW: _a3_attn_tl.constexpr,
                         HAS_DOC: _a3_attn_tl.constexpr, SCALE: _a3_attn_tl.constexpr,
                         PRECISION: _a3_attn_tl.constexpr,
                         BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr,
                         DY_S: _a3_attn_tl.constexpr):
            k0 = _a3_attn_tl.program_id(0) * BLOCK
            bhkv = _a3_attn_tl.program_id(1)
            batch, hkv = bhkv // HKV, bhkv % HKV
            ar = _a3_attn_tl.arange(0, BLOCK)
            d = _a3_attn_tl.arange(0, BD)
            ki = k0 + ar
            k = _a3_attn_matrix(K, batch, hkv, ki, d, T, D, K_S)
            v = _a3_attn_matrix(V, batch, hkv, ki, d, T, D, V_S)
            kdoc = _a3_attn_doc_rows(DOC, batch, ki, T, DOC_S, HAS_DOC)
            dk = _a3_attn_tl.full((BLOCK, BD), 0, _a3_attn_tl.float32)
            dv = _a3_attn_tl.full((BLOCK, BD), 0, _a3_attn_tl.float32)
            zero = _a3_attn_tl.full((BLOCK, BLOCK), 0, _a3_attn_tl.float32)
            begin = 0
            end = T
            if CAUSAL:
                begin = k0
            if WINDOW:
                end = _a3_attn_tl.minimum(T, k0 + BLOCK + WINDOW - 1)
            # One CTA owns a complete KV tile. Visit its sharing Q heads in fixed order.
            for q0 in range(begin, end, BLOCK):
                qi = q0 + ar
                qdoc = _a3_attn_doc_rows(DOC, batch, qi, T, DOC_S, HAS_DOC)
                mask = _a3_attn_mask(qi, ki, qdoc, kdoc, T, CAUSAL, WINDOW, HAS_DOC)
                if _a3_attn_has_pairs(mask, HAS_DOC):
                    for share in range(HQ // HKV):
                        hq = hkv * (HQ // HKV) + share
                        q = _a3_attn_matrix(Q, batch, hq, qi, d, T, D, Q_S)
                        dy = _a3_attn_matrix(DY, batch, hq, qi, d, T, D, DY_S).to(q.dtype)
                        stat = (batch.to(_a3_attn_tl.int64) * HQ + hq) * T + qi
                        lse = _a3_attn_tl.load(LSE + stat, qi < T, other=0.)
                        delta = _a3_attn_tl.load(DELTA + stat, qi < T, other=0.)
                        # Work in [key, query] layout to write both gradient tiles directly.
                        score = _a3_attn_dot(k, _a3_attn_tl.trans(q), zero, PRECISION) * (SCALE * 1.4426950408889634)
                        visible = _a3_attn_tl.trans(mask)
                        p = _a3_attn_tl.exp2(_a3_attn_tl.where(visible, score - lse[None, :], -float('inf')))
                        dp = _a3_attn_dot(v, _a3_attn_tl.trans(dy), zero, PRECISION)
                        ds = _a3_attn_tl.where(visible, p * (dp - delta[None, :]) * SCALE, 0.)
                        dv = _a3_attn_dot(p.to(dy.dtype), dy, dv, PRECISION)
                        dk = _a3_attn_dot(ds.to(q.dtype), q, dk, PRECISION)
            offsets = ((batch.to(_a3_attn_tl.int64) * T * HKV + hkv) * D
                       + ki[:, None] * (HKV * D) + d[None, :])
            valid = (ki[:, None] < T) & (d[None, :] < D)
            _a3_attn_tl.store(DK + offsets, dk, valid)
            _a3_attn_tl.store(DV + offsets, dv, valid)

        _ATTENTION_JIT = _a3_attn_forward, _a3_attn_preprocess, _a3_attn_dq, _a3_attn_dkv
        return _ATTENTION_JIT


def _a3_attention_meta(shape, hkv, strides, doc_stride, causal, window, policy, scale, bf16):
    _, hq, tokens, d = shape
    return dict(T=tokens, D=d, HQ=hq, HKV=hkv, Q_S=strides[0], K_S=strides[1], V_S=strides[2],
                DOC_S=doc_stride or (0, 0), CAUSAL=bool(causal or window), WINDOW=window,
                HAS_DOC=doc_stride is not None, SCALE=d ** -0.5 if scale is None else scale,
                PRECISION='ieee' if bf16 else policy,
                BLOCK=16 if d > 128 and not bf16 and policy == 'ieee' else 32,
                BD=max(16, 1 << (d - 1).bit_length()))


def _a3_attention_launch():
    return dict(num_warps=4, num_stages=1)


def _a3_attention_empty(like):
    import torch

    # Token-major storage lets a projection flatten the returned heads as a view.
    batch, heads, tokens, dim = like.shape
    return torch.empty((batch, tokens, heads, dim), dtype=torch.float32, device=like.device).transpose(1, 2)


def flash_forward(q, k, v, *, causal=False, window=0, docs=None, policy='ieee', scale=None):
    """CUDA tiled attention; return FP32 [B,Hq,T,D] output and an opaque backward tape.

    A positive window is causal and includes the current token. Document IDs,
    if supplied, are an integer [B,T] view and must match for every visible pair.
    The dot policy applies to FP32 inputs; BF16 inputs use native BF16 dots.
    """
    import torch

    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError('expected q [B,Hq,T,D], k and v [B,Hkv,T,D]')
    batch, hq, tokens, d = q.shape
    hkv = k.shape[1]
    if (min(batch, hq, hkv, tokens, d) <= 0 or d > 256 or hq % hkv
            or (k.shape[0], *k.shape[2:]) != (batch, tokens, d)):
        raise ValueError('incompatible attention dimensions (require Hq divisible by Hkv and 1 <= D <= 256)')
    if q.device.type != 'cuda' or k.device != q.device or v.device != q.device:
        raise ValueError('attention requires one CUDA device for q, k and v')
    if q.dtype not in (torch.float32, torch.bfloat16) or q.dtype != k.dtype or q.dtype != v.dtype:
        raise TypeError('attention requires matching FP32 or BF16 inputs')
    if not isinstance(window, int) or window < 0:
        raise ValueError('attention window must be a nonnegative integer')
    if policy not in ('ieee', 'tf32x3'):
        raise ValueError('attention dot policy must be ieee or tf32x3')
    if docs is not None and (docs.shape != (batch, tokens) or docs.device != q.device
                             or docs.dtype not in (torch.int32, torch.int64)):
        raise ValueError('attention document IDs must be int32 or int64 [B,T] on the input device')
    if scale is not None:
        scale = float(scale)
        if not math.isfinite(scale):
            raise ValueError('attention scale must be finite')
    meta = _a3_attention_meta(q.shape, hkv, (q.stride(), k.stride(), v.stride()),
                              docs.stride() if docs is not None else None,
                              causal, window, policy, scale, q.dtype == torch.bfloat16)
    forward, _, _, _ = _a3_attention_jit()
    out = _a3_attention_empty(q)
    lse = torch.empty((batch, hq, tokens), dtype=torch.float32, device=q.device)
    block = meta['BLOCK']
    grid = ((tokens + block - 1) // block, batch * hq)
    with torch.cuda.device(q.device):
        forward[grid](q, k, v, docs if docs is not None else q, out, lse, **meta, **_a3_attention_launch())
    return out, (q, k, v, docs, out, lse, meta)


def flash_backward(dy, tape):
    """Return FP32 dQ, dK, dV; each KV tile reduces all of its Q heads in one CTA."""
    import torch

    q, k, v, docs, out, lse, meta = tape
    if dy.shape != q.shape or dy.device != q.device or dy.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('attention gradient must be FP32 or BF16 with the output shape and device')
    _, preprocess, d_q, d_kv = _a3_attention_jit()
    dq, dk, dv = _a3_attention_empty(q), _a3_attention_empty(k), _a3_attention_empty(v)
    delta = torch.empty_like(lse)
    batch, hq, tokens, _ = q.shape
    n_tiles = (tokens + meta['BLOCK'] - 1) // meta['BLOCK']
    q_grid = (n_tiles, batch * hq)
    pre_meta = {name: meta[name] for name in ('T', 'D', 'HQ', 'BLOCK', 'BD')}
    dy_stride = dy.stride()
    launch = _a3_attention_launch()
    args = (q, k, v, docs if docs is not None else q, dy, lse, delta)
    with torch.cuda.device(q.device):
        preprocess[q_grid](out, dy, delta, **pre_meta, DY_S=dy_stride, **launch)
        d_q[q_grid](*args, dq, **meta, DY_S=dy_stride, **launch)
        d_kv[(n_tiles, batch * k.shape[1])](*args, dk, dv, **meta, DY_S=dy_stride, **launch)
    return dq, dk, dv


def attention_sm80_specs():
    """Yield Triton 3.1 ASTSource inputs for the attention paths without using the CUDA driver."""
    forward, preprocess, d_q, d_kv = _a3_attention_jit()
    cases = (
        # T, D, Q heads, KV heads, pointer type, dO type, causal, window, docs type, dot
        (1024, 64, 8, 8, '*fp32', '*fp32', False, 0, None, 'ieee'),
        (2048, 256, 16, 16, '*fp32', '*fp32', False, 0, None, 'ieee'),
        (65, 64, 4, 4, '*fp32', '*fp32', False, 0, None, 'tf32x3'),
        (5, 7, 4, 4, '*fp32', '*fp32', False, 0, None, 'ieee'),
        (65, 64, 16, 8, '*bf16', '*bf16', True, 0, None, 'ieee'),
        (79, 80, 8, 2, '*bf16', '*fp32', True, 37, '*i64', 'ieee'),
    )
    for tokens, d, hq, hkv, kind, dy_kind, causal, window, doc_kind, policy in cases:
        q_s = (tokens * hq * d, d, hq * d, 1)
        kv_s = (tokens * hkv * d, d, hkv * d, 1)
        doc_s = (tokens, 1) if doc_kind else None
        meta = _a3_attention_meta((2, hq, tokens, d), hkv, (q_s, kv_s, kv_s), doc_s,
                                  causal, window, policy, None, kind == '*bf16')
        launch = _a3_attention_launch()
        qkv = dict(Q=kind, K=kind, V=kind, DOC=doc_kind or kind)
        yield forward, dict(qkv, O='*fp32', LSE='*fp32'), meta, launch
        pre_meta = {name: meta[name] for name in ('T', 'D', 'HQ', 'BLOCK', 'BD')}
        yield preprocess, dict(O='*fp32', DY=dy_kind, DELTA='*fp32'), dict(pre_meta, DY_S=q_s), launch
        bwd_signature = dict(qkv, DY=dy_kind, LSE='*fp32', DELTA='*fp32')
        bwd_meta = dict(meta, DY_S=q_s)
        yield d_q, dict(bwd_signature, DQ='*fp32'), bwd_meta, launch
        yield d_kv, dict(bwd_signature, DK='*fp32', DV='*fp32'), bwd_meta, launch
