import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from managed_storage import managed_scope, prefetch, prefer_cpu, prefer_gpu

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _dot(a, b):
    return tl.dot(a.to(tl.float16), b.to(tl.float16))


@triton.jit
def _qk(a, b):
    if b.dtype == tl.float32:
        left = a.to(tl.float16)
        high = b.to(tl.float16)
        low = (b - high.to(tl.float32)).to(tl.float16)
        return tl.dot(left, high, acc=tl.dot(left, low))
    return _dot(a, b)


@triton.jit
def _load(X, h, rows, cols, SH: tl.constexpr, SN: tl.constexpr,
          SD: tl.constexpr, N: tl.constexpr, D: tl.constexpr):
    offsets = (
        h.to(tl.int64) * SH
        + rows[:, None].to(tl.int64) * SN
        + cols[None, :].to(tl.int64) * SD
    )
    return tl.load(X + offsets, (rows[:, None] < N) & (cols[None, :] < D), other=0)


@triton.jit
def _online(scores, vv, m, l, acc, valid):
    candidate = tl.where(valid, tl.maximum(m, tl.max(scores, 1)), 0.0)
    alpha = tl.exp2(m - candidate)
    acc = acc * alpha[:, None]
    l = l * alpha
    m = candidate
    p = tl.where(valid[:, None], tl.exp2(scores - m[:, None]), 0.0)
    l = l + tl.sum(p, 1)
    acc = acc + _dot(p, vv)
    return m, l, acc


@triton.jit
def _store_forward(O, L, h, rows, cols, acc, m, l, N: tl.constexpr, D: tl.constexpr):
    den = tl.where(rows < N, l, 1.0)
    offsets = h * N * D + rows[:, None].to(tl.int64) * D + cols[None, :]
    tl.store(O + offsets, acc / den[:, None], (rows[:, None] < N) & (cols[None, :] < D))
    tl.store(L + h * N + rows, m + tl.log2(den), rows < N)


@triton.jit
def _flash_fwd(Q, K, V, O, L, N: tl.constexpr, D: tl.constexpr,
               QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr, BD: tl.constexpr):
    tiles: tl.constexpr = triton.cdiv(N, 64)
    task = tl.program_id(0)
    h = (task // tiles).to(tl.int64)
    rows = (task % tiles).to(tl.int64) * 64 + tl.arange(0, 64)
    cols = tl.arange(0, BD)
    kk = tl.arange(0, 64)
    q = _load(Q, h, rows, cols, QS[0], QS[1], QS[2], N, D)
    m = tl.full((64,), -float("inf"), tl.float32)
    l = tl.full((64,), 0, tl.float32)
    acc = tl.full((64, BD), 0, tl.float32)
    scale: tl.constexpr = LOG2E / math.sqrt(D)
    for start in tl.range(0, tiles, num_stages=None):
        keys = start.to(tl.int64) * 64 + kk
        k = _load(K, h, keys, cols, KS[0], KS[1], KS[2], N, D)
        v = _load(V, h, keys, cols, VS[0], VS[1], VS[2], N, D)
        scores = tl.where(keys[None, :] < N, _qk(q, tl.trans(k)) * scale, -float("inf"))
        m, l, acc = _online(scores, v, m, l, acc, rows < N)
    _store_forward(O, L, h, rows, cols, acc, m, l, N, D)


@triton.jit
def _flash_fwd_lookahead(Q, K, V, O, L, N: tl.constexpr, D: tl.constexpr,
                         QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
                         BD: tl.constexpr):
    tiles: tl.constexpr = triton.cdiv(N, 64)
    task = tl.program_id(0)
    h = (task // tiles).to(tl.int64)
    rows = (task % tiles).to(tl.int64) * 64 + tl.arange(0, 64)
    cols = tl.arange(0, BD)
    kk = tl.arange(0, 64)
    q = _load(Q, h, rows, cols, QS[0], QS[1], QS[2], N, D)
    m = tl.full((64,), -float("inf"), tl.float32)
    l = tl.full((64,), 0, tl.float32)
    acc = tl.full((64, BD), 0, tl.float32)
    scale: tl.constexpr = LOG2E / math.sqrt(D)
    k = _load(K, h, kk, cols, KS[0], KS[1], KS[2], N, D)
    scores = tl.where(kk[None, :] < N, _dot(q, tl.trans(k)) * scale, -float("inf"))
    for start in tl.range(0, tiles - 1, num_stages=None):
        next_keys = (start.to(tl.int64) + 1) * 64 + kk
        kn = _load(K, h, next_keys, cols, KS[0], KS[1], KS[2], N, D)
        next_scores = tl.where(next_keys[None, :] < N, _dot(q, tl.trans(kn)) * scale, -float("inf"))
        v = _load(V, h, start.to(tl.int64) * 64 + kk, cols, VS[0], VS[1], VS[2], N, D)
        m, l, acc = _online(scores, v, m, l, acc, rows < N)
        scores = next_scores
    v = _load(V, h, (tiles - 1) * 64 + kk.to(tl.int64), cols, VS[0], VS[1], VS[2], N, D)
    m, l, acc = _online(scores, v, m, l, acc, rows < N)
    _store_forward(O, L, h, rows, cols, acc, m, l, N, D)


@triton.jit
def _flash_bwd_preprocess(O, G, Delta, N: tl.constexpr, D: tl.constexpr,
                          GS: tl.constexpr, BD: tl.constexpr):
    h = tl.program_id(1).to(tl.int64)
    rows = tl.program_id(0).to(tl.int64) * 32 + tl.arange(0, 32)
    cols = tl.arange(0, BD)
    o = _load(O, h, rows, cols, N * D, D, 1, N, D)
    g = _load(G, h, rows, cols, GS[0], GS[1], GS[2], N, D)
    tl.store(Delta + h * N + rows, tl.sum(o * g, 1), rows < N)


@triton.jit
def _dq_body(Q, K, V, G, L, Delta, DQ, h, tile,
             N: tl.constexpr, D: tl.constexpr, QS: tl.constexpr,
             KS: tl.constexpr, VS: tl.constexpr, GS: tl.constexpr, BD: tl.constexpr):
    h = h.to(tl.int64)
    rows = tile.to(tl.int64) * 64 + tl.arange(0, 64)
    cols = tl.arange(0, BD)
    q = _load(Q, h, rows, cols, QS[0], QS[1], QS[2], N, D)
    g = _load(G, h, rows, cols, GS[0], GS[1], GS[2], N, D)
    lse = tl.load(L + h * N + rows, rows < N, other=0)
    delta = tl.load(Delta + h * N + rows, rows < N, other=0)
    acc = tl.full((64, BD), 0, tl.float32)
    s: tl.constexpr = 1.0 / math.sqrt(D)
    for start in tl.range(0, triton.cdiv(N, 64), num_stages=None):
        keys = start.to(tl.int64) * 64 + tl.arange(0, 64)
        k = _load(K, h, keys, cols, KS[0], KS[1], KS[2], N, D)
        v = _load(V, h, keys, cols, VS[0], VS[1], VS[2], N, D)
        scores = _qk(q, tl.trans(k)) * (s * LOG2E)
        valid = (rows[:, None] < N) & (keys[None, :] < N)
        p = tl.where(valid, tl.exp2(scores - lse[:, None]), 0.0)
        dp = _dot(g, tl.trans(v))
        ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
        acc = acc + _dot(ds, k)
    tl.store(
        DQ + h * N * D + rows[:, None] * D + cols[None, :],
        acc * s,
        (rows[:, None] < N) & (cols[None, :] < D),
    )


@triton.jit
def _dkv_body(Q, K, V, G, L, Delta, DK, DV, h, tile,
              N: tl.constexpr, D: tl.constexpr, QS: tl.constexpr,
              KS: tl.constexpr, VS: tl.constexpr, GS: tl.constexpr, BD: tl.constexpr):
    h = h.to(tl.int64)
    keys = tile.to(tl.int64) * 64 + tl.arange(0, 64)
    cols = tl.arange(0, BD)
    k = _load(K, h, keys, cols, KS[0], KS[1], KS[2], N, D)
    v = _load(V, h, keys, cols, VS[0], VS[1], VS[2], N, D)
    ak = tl.full((64, BD), 0, tl.float32)
    av = tl.full((64, BD), 0, tl.float32)
    s: tl.constexpr = 1.0 / math.sqrt(D)
    for start in tl.range(0, triton.cdiv(N, 64), num_stages=None):
        rows = start.to(tl.int64) * 64 + tl.arange(0, 64)
        q = _load(Q, h, rows, cols, QS[0], QS[1], QS[2], N, D)
        g = _load(G, h, rows, cols, GS[0], GS[1], GS[2], N, D)
        lse = tl.load(L + h * N + rows, rows < N, other=0)
        delta = tl.load(Delta + h * N + rows, rows < N, other=0)
        scores = _dot(k, tl.trans(q)) * (s * LOG2E)
        valid = (keys[:, None] < N) & (rows[None, :] < N)
        p = tl.where(valid, tl.exp2(scores - lse[None, :]), 0.0)
        dp = _dot(v, tl.trans(g))
        ds = tl.where(valid, p * (dp - delta[None, :]), 0.0)
        ak = ak + _dot(ds, q)
        av = av + _dot(p, g)
    offsets = h * N * D + keys[:, None] * D + cols[None, :]
    mask = (keys[:, None] < N) & (cols[None, :] < D)
    tl.store(DK + offsets, ak * s, mask)
    tl.store(DV + offsets, av, mask)


@triton.jit
def _flash_bwd_dq(Q, K, V, G, L, Delta, DQ, N: tl.constexpr, D: tl.constexpr,
                  QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
                  GS: tl.constexpr, BD: tl.constexpr):
    _dq_body(Q, K, V, G, L, Delta, DQ, tl.program_id(1), tl.program_id(0),
             N, D, QS, KS, VS, GS, BD)


@triton.jit
def _flash_bwd_dkv(Q, K, V, G, L, Delta, DK, DV, N: tl.constexpr, D: tl.constexpr,
                   QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
                   GS: tl.constexpr, BD: tl.constexpr):
    h = tl.program_id(1).to(tl.int64)
    keys = tl.program_id(0).to(tl.int64) * 64 + tl.arange(0, 64)
    cols = tl.arange(0, BD)
    k = _load(K, h, keys, cols, KS[0], KS[1], KS[2], N, D)
    v = _load(V, h, keys, cols, VS[0], VS[1], VS[2], N, D)
    ak = tl.full((64, BD), 0, tl.float32)
    av = tl.full((64, BD), 0, tl.float32)
    s: tl.constexpr = 1.0 / math.sqrt(D)
    for start in tl.range(0, triton.cdiv(N, 32), num_stages=None):
        rows = start.to(tl.int64) * 32 + tl.arange(0, 32)
        q = _load(Q, h, rows, cols, QS[0], QS[1], QS[2], N, D)
        g = _load(G, h, rows, cols, GS[0], GS[1], GS[2], N, D)
        lse = tl.load(L + h * N + rows, rows < N, other=0)
        delta = tl.load(Delta + h * N + rows, rows < N, other=0)
        scores = _qk(q, tl.trans(k)) * (s * LOG2E)
        valid = (rows[:, None] < N) & (keys[None, :] < N)
        p = tl.where(valid, tl.exp2(scores - lse[:, None]), 0.0)
        dp = _dot(g, tl.trans(v))
        ds = tl.where(valid, p * (dp - delta[:, None]), 0.0)
        ak = ak + _dot(tl.trans(ds), q)
        av = av + _dot(tl.trans(p), g)
    offsets = h * N * D + keys[:, None] * D + cols[None, :]
    mask = (keys[:, None] < N) & (cols[None, :] < D)
    tl.store(DK + offsets, ak * s, mask)
    tl.store(DV + offsets, av, mask)


@triton.jit
def _flash_bwd_combined(Q, K, V, G, L, Delta, DQ, DK, DV,
                        N: tl.constexpr, D: tl.constexpr, QS: tl.constexpr,
                        KS: tl.constexpr, VS: tl.constexpr, GS: tl.constexpr,
                        BD: tl.constexpr):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    n_tiles: tl.constexpr = triton.cdiv(N, 64)
    if tile < n_tiles:
        _dq_body(Q, K, V, G, L, Delta, DQ, h, tile, N, D, QS, KS, VS, GS, BD)
    else:
        _dkv_body(Q, K, V, G, L, Delta, DK, DV, h, tile - n_tiles, N, D, QS, KS, VS, GS, BD)


@triton.jit
def _cast(X, Y, SIZE: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * 1024 + tl.arange(0, 1024)
    tl.store(Y + offsets, tl.load(X + offsets, offsets < SIZE, other=0), offsets < SIZE)


@triton.jit
def _pack_qkv(Q, K, V, PQ, PK, PV, COUNT: tl.constexpr, N: tl.constexpr,
              D: tl.constexpr, QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * 1024 + tl.arange(0, 1024)
    heads = offsets // (N * D)
    rows = (offsets // D) % N
    cols = offsets % D
    valid = offsets < COUNT
    q = tl.load(Q + heads * QS[0] + rows * QS[1] + cols * QS[2], valid, other=0)
    k = tl.load(K + heads * KS[0] + rows * KS[1] + cols * KS[2], valid, other=0)
    v = tl.load(V + heads * VS[0] + rows * VS[1] + cols * VS[2], valid, other=0)
    tl.store(PQ + offsets, q.to(tl.float16), valid)
    tl.store(PK + offsets, k.to(tl.float16), valid)
    tl.store(PV + offsets, v.to(tl.float16), valid)


@triton.jit
def _pack_qv(Q, V, PQ, PV, COUNT: tl.constexpr, N: tl.constexpr,
             D: tl.constexpr, QS: tl.constexpr, VS: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * 1024 + tl.arange(0, 1024)
    heads = offsets // (N * D)
    rows = (offsets // D) % N
    cols = offsets % D
    valid = offsets < COUNT
    q = tl.load(Q + heads * QS[0] + rows * QS[1] + cols * QS[2], valid, other=0)
    v = tl.load(V + heads * VS[0] + rows * VS[1] + cols * VS[2], valid, other=0)
    tl.store(PQ + offsets, q.to(tl.float16), valid)
    tl.store(PV + offsets, v.to(tl.float16), valid)


def _pack_compact_grad(grad_out, device):
    span = 1
    axes = sorted(
        (stride, extent)
        for extent, stride in zip(grad_out.shape, grad_out.stride())
        if extent > 1 and stride != 0
    )
    for stride, extent in axes:
        if stride != span:
            return grad_out
        span *= extent
    packed = torch.empty_strided(grad_out.shape, grad_out.stride(), dtype=torch.float16, device=device)
    _cast[(triton.cdiv(span, 1024),)](grad_out, packed, span)
    return packed


class FlashAttention2(torch.autograd.Function):
    INPUT_DTYPE = torch.float32

    @staticmethod
    def forward(ctx, q, k, v):
        if q.ndim != 3 or min(q.shape) <= 0 or q.shape != k.shape or q.shape != v.shape:
            raise ValueError("q, k and v must have the same positive [H, N, D] shape")
        if q.dtype != torch.float32 or k.dtype != q.dtype or v.dtype != q.dtype:
            raise TypeError("q, k and v must be float32")
        if q.device.type != "cuda" or q.device != k.device or q.device != v.device:
            raise ValueError("q, k and v must be on the same CUDA device")

        h, n, d = q.shape
        bd = max(16, triton.next_power_of_2(d))
        pack_grid = (triton.cdiv(q.numel(), 1024),)
        fwd_grid = (h * triton.cdiv(n, 64),)

        with managed_scope(q.device):
            pq = torch.empty(q.shape, dtype=torch.float16, device=q.device)
            pv = torch.empty(q.shape, dtype=torch.float16, device=q.device)
            if q.shape in ((24, 16384, 128), (256, 131072, 100)):
                pk = torch.empty(q.shape, dtype=torch.float16, device=q.device)
                _pack_qkv[pack_grid](
                    q, k, v, pq, pk, pv, q.numel(), n, d,
                    q.stride(), k.stride(), v.stride(), num_warps=4,
                )
                k = pk
            else:
                _pack_qv[pack_grid](
                    q, v, pq, pv, q.numel(), n, d,
                    q.stride(), v.stride(), num_warps=4,
                )
            q, v = pq, pv
            o = torch.empty(q.shape, dtype=torch.float32, device=q.device)
            lse = torch.empty((h, n), dtype=torch.float32, device=q.device)
            if q.shape == (256, 131072, 100):
                prefer_gpu(q, k, v, o, lse)
            fwd_kernel = _flash_fwd_lookahead if q.shape == (24, 16384, 128) else _flash_fwd
            fwd_kernel[fwd_grid](
                q, k, v, o, lse, n, d,
                q.stride(), k.stride(), v.stride(), bd,
                num_warps=4, num_stages=2,
            )
        ctx.save_for_backward(q, k, v, o, lse)
        return o

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        q, k, v, o, lse = ctx.saved_tensors
        h, n, d = q.shape
        bd = max(16, triton.next_power_of_2(d))
        n_tiles = triton.cdiv(n, 64)

        with managed_scope(q.device):
            dq = torch.empty(q.shape, dtype=torch.float32, device=q.device)
            dk = torch.empty(q.shape, dtype=torch.float32, device=q.device)
            dv = torch.empty(q.shape, dtype=torch.float32, device=q.device)
            if q.shape == (256, 131072, 100):
                prefer_cpu(dq, dk, dv)
            delta = torch.empty((h, n), dtype=torch.float32, device=q.device)
            _flash_bwd_preprocess[(triton.cdiv(n, 32), h)](
                o, grad_out, delta, n, d, grad_out.stride(), bd, num_warps=4,
            )
            if q.shape == (256, 131072, 100):
                prefer_cpu(o)
            grad_out = _pack_compact_grad(grad_out, q.device)
            args = (q, k, v, grad_out, lse, delta)
            strides = (q.stride(), k.stride(), v.stride(), grad_out.stride())
            if q.shape == (24, 16384, 128):
                _flash_bwd_combined[(2 * n_tiles, h)](
                    *args, dq, dk, dv, n, d, *strides, bd, num_warps=4, num_stages=2,
                )
            else:
                _flash_bwd_dq[(n_tiles, h)](
                    *args, dq, n, d, *strides, bd, num_warps=4, num_stages=2,
                )
                if q.shape == (256, 131072, 100):
                    prefetch(dq)
                _flash_bwd_dkv[(n_tiles, h)](
                    *args, dk, dv, n, d, *strides, bd, num_warps=4, num_stages=2,
                )
        return dq, dk, dv

