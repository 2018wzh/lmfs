import math
from threading import Lock as _A3AttentionLock

from ..segments import continuous_segments


_ATTENTION_JIT = None
_ATTENTION_JIT_LOCK = _A3AttentionLock()


def _a3_attention_jit():
    # Triton 3.1 resolves JIT names through the defining module, not a closure.
    global _ATTENTION_JIT, _a3_attn_tl, _a3_attn_matrix, _a3_attn_doc_rows, _a3_attn_offsets
    global _a3_attn_stride, _a3_attn_wrapped_strides
    global _a3_attn_mask, _a3_attn_has_pairs, _a3_attn_dot, _a3_attn_tile
    global _a3_attn_score, _a3_attn_log_weight, _a3_attn_prob, _a3_attn_ds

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
        def _a3_attn_doc_rows(DOC, batch, rows, T: _a3_attn_tl.constexpr,
                              S: _a3_attn_tl.constexpr, HAS_DOC: _a3_attn_tl.constexpr):
            if HAS_DOC:
                offsets = (batch.to(_a3_attn_tl.int64) * _a3_attn_stride(S, 0)
                           + rows.to(_a3_attn_tl.int64) * _a3_attn_stride(S, 1))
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
        def _a3_attn_score(a, b, zero, SCALE: _a3_attn_tl.constexpr, PRECISION: _a3_attn_tl.constexpr):
            score = zero
            if SCALE != 0.:
                score = _a3_attn_dot(a, _a3_attn_tl.trans(b), zero, PRECISION)
                if SCALE < 0.:
                    score = -score
            return score

        @triton.jit
        def _a3_attn_log_weight(diff, SCALE: _a3_attn_tl.constexpr):
            # Separate the multipliers when their product might overflow FP32.
            if SCALE > 3.4028234663852886e38 or SCALE < -3.4028234663852886e38:
                magnitude: _a3_attn_tl.constexpr = -SCALE if SCALE < 0 else SCALE
                diff = (diff.to(_a3_attn_tl.float64) * magnitude).to(_a3_attn_tl.float32) * 1.4426950408889634
            elif SCALE > 2e38:
                diff = (diff * SCALE).to(_a3_attn_tl.float32) * 1.4426950408889634
            elif SCALE < -2e38:
                diff = (diff * (-SCALE)).to(_a3_attn_tl.float32) * 1.4426950408889634
            elif SCALE > 0.:
                diff = diff * (SCALE * 1.4426950408889634)
            elif SCALE < 0.:
                diff = diff * (-SCALE * 1.4426950408889634)
            # SCALE == 0 already has zero raw scores; keep -inf for unseen rows.
            return diff.to(_a3_attn_tl.float32)

        @triton.jit
        def _a3_attn_prob(score, mask, anchor, log_sum, SCALE: _a3_attn_tl.constexpr):
            return _a3_attn_tl.exp2(_a3_attn_tl.where(
                mask, _a3_attn_log_weight(score - anchor[:, None], SCALE) - log_sum[:, None], -float('inf')))

        @triton.jit
        def _a3_attn_ds(p, dp, delta, mask, SCALE: _a3_attn_tl.constexpr):
            ds = p * (dp - delta)
            if SCALE >= -1. and SCALE <= 1.:
                ds = (ds * SCALE).to(_a3_attn_tl.float32)
            return _a3_attn_tl.where(mask, ds, 0.)

        @triton.jit
        def _a3_attn_forward(Q, K, V, DOC, O, STATS,
                             T: _a3_attn_tl.constexpr, D: _a3_attn_tl.constexpr,
                             HQ: _a3_attn_tl.constexpr, HKV: _a3_attn_tl.constexpr,
                             Q_S: _a3_attn_tl.constexpr, K_S: _a3_attn_tl.constexpr,
                             V_S: _a3_attn_tl.constexpr, DOC_S: _a3_attn_tl.constexpr,
                             CAUSAL: _a3_attn_tl.constexpr, WINDOW: _a3_attn_tl.constexpr,
                             HAS_DOC: _a3_attn_tl.constexpr, SCALE: _a3_attn_tl.constexpr,
                             PRECISION: _a3_attn_tl.constexpr,
                             BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr):
            q0, bh = _a3_attn_tile(T, BLOCK)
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
                    score = _a3_attn_score(q, k, zero, SCALE, PRECISION)
                    score = _a3_attn_tl.where(mask, score, -float('inf'))
                    next_max = _a3_attn_tl.maximum(row_max, _a3_attn_tl.max(score, 1))
                    # Keep the anchor in raw-score units, including when scaled scores overflow.
                    shift = _a3_attn_tl.where(next_max == -float('inf'), 0., next_max)
                    alpha = _a3_attn_tl.exp2(_a3_attn_log_weight(row_max - shift, SCALE))
                    p = _a3_attn_tl.exp2(_a3_attn_log_weight(score - shift[:, None], SCALE))
                    row_sum = alpha * row_sum + _a3_attn_tl.sum(p, 1)
                    v = _a3_attn_matrix(V, batch, hkv, ki, d, T, D, V_S)
                    acc = _a3_attn_dot(p.to(v.dtype), v, acc * alpha[:, None], PRECISION)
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
                        CAUSAL: _a3_attn_tl.constexpr, WINDOW: _a3_attn_tl.constexpr,
                        HAS_DOC: _a3_attn_tl.constexpr, SCALE: _a3_attn_tl.constexpr,
                        PRECISION: _a3_attn_tl.constexpr,
                        BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr,
                        DY_S: _a3_attn_tl.constexpr, MATCH_QKV_DTYPE: _a3_attn_tl.constexpr):
            q0, bh = _a3_attn_tile(T, BLOCK)
            batch, hq = bh // HQ, bh % HQ
            hkv = hq // (HQ // HKV)
            ar = _a3_attn_tl.arange(0, BLOCK)
            d = _a3_attn_tl.arange(0, BD)
            qi = q0 + ar
            dq = _a3_attn_tl.full((BLOCK, BD), 0, _a3_attn_tl.float32)
            if SCALE != 0.:
                q = _a3_attn_matrix(Q, batch, hq, qi, d, T, D, Q_S)
                dy = _a3_attn_matrix(DY, batch, hq, qi, d, T, D, DY_S)
                if MATCH_QKV_DTYPE or q.dtype == _a3_attn_tl.float32:
                    dy = dy.to(q.dtype)
                qdoc = _a3_attn_doc_rows(DOC, batch, qi, T, DOC_S, HAS_DOC)
                stat = bh.to(_a3_attn_tl.int64) * T + qi
                anchor = _a3_attn_tl.load(STATS + 2 * stat, qi < T, other=0.)
                log_sum = _a3_attn_tl.load(STATS + 2 * stat + 1, qi < T, other=0.)
                delta = _a3_attn_tl.load(DELTA + stat, qi < T, other=0.)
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
                        score = _a3_attn_score(q, k, zero, SCALE, PRECISION)
                        p = _a3_attn_prob(score, mask, anchor, log_sum, SCALE)
                        dp = _a3_attn_dot(dy, _a3_attn_tl.trans(v.to(dy.dtype)), zero, PRECISION)
                        ds = _a3_attn_ds(p, dp, delta[:, None], mask, SCALE)
                        dq = _a3_attn_dot(ds.to(dy.dtype), k.to(dy.dtype), dq, PRECISION)
                if SCALE < -1. or SCALE > 1.:
                    # Large scales apply after contracting, so opposing contributions cancel first.
                    if SCALE > 3.4028234663852886e38 or SCALE < -3.4028234663852886e38:
                        dq = dq.to(_a3_attn_tl.float64)
                    dq = (dq * SCALE).to(_a3_attn_tl.float32)
            offsets = _a3_attn_offsets(batch, hq, qi, d, (T * HQ * D, D, HQ * D, 1))
            _a3_attn_tl.store(DQ + offsets, dq, (qi[:, None] < T) & (d[None, :] < D))

        @triton.jit
        def _a3_attn_dkv(Q, K, V, DOC, DY, STATS, DELTA, DK, DV,
                         T: _a3_attn_tl.constexpr, D: _a3_attn_tl.constexpr,
                         HQ: _a3_attn_tl.constexpr, HKV: _a3_attn_tl.constexpr,
                         Q_S: _a3_attn_tl.constexpr, K_S: _a3_attn_tl.constexpr,
                         V_S: _a3_attn_tl.constexpr, DOC_S: _a3_attn_tl.constexpr,
                         CAUSAL: _a3_attn_tl.constexpr, WINDOW: _a3_attn_tl.constexpr,
                         HAS_DOC: _a3_attn_tl.constexpr, SCALE: _a3_attn_tl.constexpr,
                         PRECISION: _a3_attn_tl.constexpr,
                         BLOCK: _a3_attn_tl.constexpr, BD: _a3_attn_tl.constexpr,
                         DY_S: _a3_attn_tl.constexpr, MATCH_QKV_DTYPE: _a3_attn_tl.constexpr):
            k0, bhkv = _a3_attn_tile(T, BLOCK)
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
                        dy = _a3_attn_matrix(DY, batch, hq, qi, d, T, D, DY_S)
                        if MATCH_QKV_DTYPE or q.dtype == _a3_attn_tl.float32:
                            dy = dy.to(q.dtype)
                        stat = (batch.to(_a3_attn_tl.int64) * HQ + hq) * T + qi
                        anchor = _a3_attn_tl.load(STATS + 2 * stat, qi < T, other=0.)
                        log_sum = _a3_attn_tl.load(STATS + 2 * stat + 1, qi < T, other=0.)
                        # Match the forward score dot order, then contract in [key, query] layout.
                        score = _a3_attn_score(q, k, zero, SCALE, PRECISION)
                        p = _a3_attn_tl.trans(_a3_attn_prob(score, mask, anchor, log_sum, SCALE))
                        dv = _a3_attn_dot(p.to(dy.dtype), dy, dv, PRECISION)
                        if SCALE != 0.:
                            delta = _a3_attn_tl.load(DELTA + stat, qi < T, other=0.)
                            dp = _a3_attn_dot(v.to(dy.dtype), _a3_attn_tl.trans(dy), zero, PRECISION)
                            ds = _a3_attn_ds(p, dp, delta[None, :], _a3_attn_tl.trans(mask), SCALE)
                            dk = _a3_attn_dot(ds.to(dy.dtype), q.to(dy.dtype), dk, PRECISION)
            if SCALE < -1. or SCALE > 1.:
                if SCALE > 3.4028234663852886e38 or SCALE < -3.4028234663852886e38:
                    dk = dk.to(_a3_attn_tl.float64)
                dk = (dk * SCALE).to(_a3_attn_tl.float32)
            offsets = _a3_attn_offsets(batch, hkv, ki, d, (T * HKV * D, D, HKV * D, 1))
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


def _a3_attention_backward_meta(meta, mixed_do, *, match_qkv_dtype=False):
    block = 16 if mixed_do and not match_qkv_dtype and meta['D'] > 128 else meta['BLOCK']
    return dict(meta, BLOCK=block, MATCH_QKV_DTYPE=match_qkv_dtype)


def _a3_attention_launch():
    return dict(num_warps=4, num_stages=1)


def _a3_attention_empty(like):
    import torch

    # Token-major storage lets a projection flatten the returned heads as a view.
    batch, heads, tokens, dim = like.shape
    return torch.empty((batch, tokens, heads, dim), dtype=torch.float32, device=like.device).transpose(1, 2)


def flash_forward(q, k, v, *, causal=False, window=0, docs=None, policy='ieee', scale=None, presegmented=False):
    """CUDA tiled attention; return FP32 [B,Hq,T,D] output and an opaque backward tape.

    A positive window is causal and includes the current token. Document IDs
    delimit contiguous segments; equal IDs separated by another ID cannot attend
    to each other. Internal callers can pass segment IDs with presegmented=True.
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
    if not presegmented:
        docs = continuous_segments(docs)
    meta = _a3_attention_meta(q.shape, hkv, (q.stride(), k.stride(), v.stride()),
                              docs.stride() if docs is not None else None,
                              causal, window, policy, scale, q.dtype == torch.bfloat16)
    forward, _, _, _ = _a3_attention_jit()
    out = _a3_attention_empty(q)
    stats = torch.empty((batch, hq, tokens, 2), dtype=torch.float32, device=q.device)
    block = meta['BLOCK']
    grid = (((tokens + block - 1) // block) * batch * hq,)
    with torch.cuda.device(q.device):
        forward[grid](q, k, v, docs if docs is not None else q, out, stats, **meta, **_a3_attention_launch())
    return out, (q, k, v, docs, out, stats, meta)


def flash_backward(dy, tape, *, match_qkv_dtype=False):
    """Return FP32 dQ, dK, dV. By default, preserve FP32 upstream gradients.

    Training can use the QKV dtype for the contractions while still computing
    the softmax delta from the original upstream gradient in FP32.
    """
    import torch

    q, k, v, docs, out, stats, meta = tape
    if dy.shape != q.shape or dy.device != q.device or dy.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('attention gradient must be FP32 or BF16 with the output shape and device')
    _, preprocess, d_q, d_kv = _a3_attention_jit()
    dq, dk, dv = _a3_attention_empty(q), _a3_attention_empty(k), _a3_attention_empty(v)
    batch, hq, tokens, _ = q.shape
    meta = _a3_attention_backward_meta(meta, q.dtype == torch.bfloat16 and dy.dtype == torch.float32,
                                       match_qkv_dtype=match_qkv_dtype)
    n_tiles = (tokens + meta['BLOCK'] - 1) // meta['BLOCK']
    q_grid = (n_tiles * batch * hq,)
    dy_stride = dy.stride()
    launch = _a3_attention_launch()
    delta = torch.empty((batch, hq, tokens), dtype=torch.float32, device=q.device) if meta['SCALE'] else stats
    args = (q, k, v, docs if docs is not None else q, dy, stats, delta)
    with torch.cuda.device(q.device):
        if meta['SCALE']:
            pre_meta = {name: meta[name] for name in ('T', 'D', 'HQ', 'BLOCK', 'BD')}
            preprocess[q_grid](out, dy, delta, **pre_meta, DY_S=dy_stride, **launch)
        d_q[q_grid](*args, dq, **meta, DY_S=dy_stride, **launch)
        d_kv[(n_tiles * batch * k.shape[1],)](*args, dk, dv, **meta, DY_S=dy_stride, **launch)
    return dq, dk, dv


def attention_sm80_specs():
    """Yield Triton 3.1 ASTSource inputs for the attention paths without using the CUDA driver."""
    forward, preprocess, d_q, d_kv = _a3_attention_jit()
    cases = (
        # T, D, HQ, HKV, QKV, dO, causal, window, docs, dot, scale, wide strides, training contractions
        (1024, 64, 8, 8, '*fp32', '*fp32', False, 0, None, 'ieee', None, False, False),
        (2048, 256, 16, 16, '*fp32', '*fp32', False, 0, None, 'ieee', None, False, False),
        (65, 64, 4, 4, '*fp32', '*fp32', False, 0, None, 'tf32x3', None, False, False),
        (5, 7, 4, 4, '*fp32', '*fp32', False, 0, None, 'ieee', 1e38, True, False),
        (65, 64, 16, 8, '*bf16', '*bf16', True, 0, None, 'ieee', None, False, False),
        (79, 80, 8, 2, '*bf16', '*fp32', True, 37, '*i64', 'ieee', None, False, False),
        (65, 256, 8, 2, '*bf16', '*fp32', False, 0, '*i32', 'ieee', -1e100, False, False),
        (65, 32, 8, 2, '*fp32', '*bf16', True, 17, None, 'ieee', 0., False, False),
        (4096, 64, 25, 25, '*bf16', '*fp32', True, 1024, None, 'ieee', None, False, True),
        (4096, 64, 25, 25, '*bf16', '*fp32', True, 0, '*i64', 'ieee', None, False, True),
    )
    for tokens, d, hq, hkv, kind, dy_kind, causal, window, doc_kind, policy, scale, wide, training in cases:
        q_s = (tokens * hq * d, d, hq * d, 1)
        kv_s = (tokens * hkv * d, d, hkv * d, 1)
        if wide:
            q_s = kv_s = (1 << 34, 1 << 33, 1 << 30, 1 << 29)
        doc_s = (tokens, 1) if doc_kind else None
        meta = _a3_attention_meta((2, hq, tokens, d), hkv, (q_s, kv_s, kv_s), doc_s,
                                  causal, window, policy, scale, kind == '*bf16')
        launch = _a3_attention_launch()
        qkv = dict(Q=kind, K=kind, V=kind, DOC=doc_kind or kind)
        yield forward, dict(qkv, O='*fp32', STATS='*fp32'), meta, launch
        meta = _a3_attention_backward_meta(meta, kind == '*bf16' and dy_kind == '*fp32', match_qkv_dtype=training)
        if meta['SCALE']:
            pre_meta = {name: meta[name] for name in ('T', 'D', 'HQ', 'BLOCK', 'BD')}
            yield preprocess, dict(O='*fp32', DY=dy_kind, DELTA='*fp32'), dict(pre_meta, DY_S=q_s), launch
        bwd_signature = dict(qkv, DY=dy_kind, STATS='*fp32', DELTA='*fp32')
        bwd_meta = dict(meta, DY_S=q_s)
        yield d_q, dict(bwd_signature, DQ='*fp32'), bwd_meta, launch
        yield d_kv, dict(bwd_signature, DK='*fp32', DV='*fp32'), bwd_meta, launch
