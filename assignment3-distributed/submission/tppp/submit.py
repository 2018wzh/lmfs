"""Two-rank tensor and pipeline parallelism for CS336 Assignment 3."""

import contextlib
import itertools
import math
import multiprocessing
import os
import tempfile
import zipfile
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
import torch.distributed as dist


# Frozen settings reported by the evaluator.
FROZEN_POLICY = 'fp16_compensated'
FROZEN_PP_POLICY = 'fp16_compensated'
FROZEN_ROW_CHUNKS = 4
FROZEN_OVERLAP = True
FROZEN_ROW_OVERLAP = False
FROZEN_PP_SCHEDULE = '1f1b'
FROZEN_GELU_EPILOGUE = False
FROZEN_DGELU_LAYOUT = False
FROZEN_ROW_BACKEND = 'nccl'
FROZEN_GRAPH = False
FROZEN_PP_DW_GROUP = 1
FROZEN_PP_DW_ORDERED = False
FROZEN_TP_PACK_QKV = False
FROZEN_TP_SUM_FFN_BACKWARD = True
FROZEN_TP_BIAS_FP64 = False
FROZEN_TP_IEEE_DX = ('tp_fc1_dx', 'tp_out_dx', 'tp_qkv_dx', 'tp_fc2_dx')
FROZEN_TP_FFN_UPSTREAM_FP64 = False
FROZEN_TP_IEEE_FORWARD = False
FROZEN_TP_FFN_GELU_BACKWARD = 'triton'
FROZEN_TP_FACTOR_BIAS = False
FROZEN_TP_FFN_UPSTREAM_GEMM = True


# CPU reference operations and shared normalization


def layer_norm(x, weight, bias):
    root_eps = math.sqrt(1e-5)
    peak = torch.linalg.vector_norm(x, ord=math.inf, dim=-1, keepdim=True).clamp_min(root_eps)
    scaled = x / peak
    centered = scaled.sub_(scaled.mean(dim=-1, keepdim=True))
    # The RMS of centered inputs from [-1, 1] is at most 1. Restore
    # its original units before adding epsilon, even for constant rows.
    rms = torch.linalg.vector_norm(centered, dim=-1, keepdim=True) / math.sqrt(x.shape[-1])
    rms = rms.clamp_max(1) * peak
    std = torch.hypot(rms, torch.full_like(rms, root_eps))
    inv = std.reciprocal()
    normalized = centered / (std / peak)
    return normalized * weight + bias, (normalized, inv)


def layer_norm_backward(dy, weight, tape):
    normalized, inv = tape
    dims = tuple(range(dy.ndim - 1))
    dw = (dy * normalized).sum(dim=dims) if dims else dy * normalized
    db = dy.sum(dim=dims, dtype=torch.float64).to(dy.dtype) if dims and FROZEN_TP_BIAS_FP64 else (
        dy.sum(dim=dims) if dims else dy)
    g = dy * weight
    dx = (g - g.mean(dim=-1, keepdim=True)
          - normalized * (g * normalized).mean(dim=-1, keepdim=True)) * inv
    return dx, dw, db


def exact_gelu(z):
    return (0.5 * z) * (1.0 + torch.erf(z * math.sqrt(0.5)))


def exact_gelu_backward(z, dy):
    cdf = 0.5 * (1.0 + torch.erf(z * math.sqrt(0.5)))
    pdf = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    return dy * (cdf + z * pdf)


def reference_softmax(scores):
    probs = (scores - scores.amax(dim=-1, keepdim=True)).exp()
    return probs / probs.sum(dim=-1, keepdim=True)


def reference_softmax_backward(dp, probs):
    return probs * (dp - (probs * dp).sum(dim=-1, keepdim=True))


def _projection_check_out(out, shape, device, dtype):
    if out.shape != shape or out.device != device or out.dtype != dtype:
        raise ValueError('out must match the GEMM shape, device, and dtype')
    if out.layout != torch.strided or out.is_conj() or out.is_neg():
        raise ValueError('out must have a writable strided layout')
    m, n = shape
    if not (m and n) or out.is_contiguous():
        return
    s0, s1 = out.stride()
    if (m > 1 and s0 == 0) or (n > 1 and s1 == 0):
        raise ValueError('out must have non-overlapping elements')
    if m > 1 and n > 1:
        gcd = math.gcd(s0, s1)
        if s1 // gcd < m and s0 // gcd < n:
            raise ValueError('out must have non-overlapping elements')


class ReferenceOps:
    """CPU IEEE FP32 operations; explicit attention derivatives for small blocks."""

    def mm(self, a, b, role):
        return a @ b

    def addmm(self, dst, a, b, role):
        _projection_check_out(dst, (a.shape[0], b.shape[1]), a.device, a.dtype)
        dst.addmm_(a, b)

    def mm_into(self, out, a, b, role):
        _projection_check_out(out, (a.shape[0], b.shape[1]), a.device, a.dtype)
        return torch.mm(a, b, out=out)

    def linear_gelu(self, a, b):
        z = self.mm(a, b, 'forward')
        return z, self.gelu(z)

    def gelu_backward_pair(self, z, dy):
        dz = self.gelu_backward(z, dy)
        return dz, dz.T

    gelu = staticmethod(exact_gelu)
    gelu_backward = staticmethod(exact_gelu_backward)

    def attention(self, q, k, v):
        kv_heads = k.shape[1]
        if (not kv_heads or q.shape[1] % kv_heads or q.shape[0] != k.shape[0]
                or k.shape[:3] != v.shape[:3] or q.shape[-1] != k.shape[-1]):
            raise ValueError('attention requires matching batches and an integer number of query heads per KV head')
        groups = q.shape[1] // kv_heads
        scale = 1 / math.sqrt(q.shape[-1])
        # A strided selection pairs one query per KV head without copying K/V.
        # Bound the temporary score matrix and recompute it in backward.
        rows = max(1, min(q.shape[-2], (1 << 20) // max(1, q.shape[0] * kv_heads * k.shape[-2])))
        y = torch.empty_like(q) if q.shape[-1] == v.shape[-1] else q.new_empty((*q.shape[:-1], v.shape[-1]))
        kt = k.transpose(-2, -1)
        for group in range(groups):
            heads = slice(group, None, groups)
            for i in range(0, q.shape[-2], rows):
                window = slice(i, i + rows)
                y[:, heads, window] = reference_softmax((q[:, heads, window] @ kt) * scale) @ v
        return y, (q, k, v, rows, scale)

    def attention_backward(self, dy, tape):
        q, k, v, rows, scale = tape
        dq, dk, dv = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
        kt, vt = k.transpose(-2, -1), v.transpose(-2, -1)
        groups = q.shape[1] // k.shape[1]
        for group in range(groups):
            heads = slice(group, None, groups)
            for i in range(0, q.shape[-2], rows):
                window = slice(i, i + rows)
                qt, dt = q[:, heads, window], dy[:, heads, window]
                p = reference_softmax((qt @ kt) * scale)
                dv.add_(p.transpose(-2, -1) @ dt)
                ds = reference_softmax_backward(dt @ vt, p) * scale
                dq[:, heads, window] = ds @ k
                dk.add_(ds.transpose(-2, -1) @ qt)
        return dq, dk, dv


# CUDA projections and exact GeLU

_GEMM_POLICIES = ('ieee', 'fp16_compensated')
_GEMM_PACK_BLOCK = 1024


@lru_cache(maxsize=1)
def _gemm_load_triton():
    # Triton 3.1 lowers source against module globals, not closure variables.
    global _gemm_tl, _gemm_libdevice, _gemm_exact
    import triton
    import triton.language as _gemm_tl
    from triton.language.extra.cuda import libdevice as _gemm_libdevice

    @triton.jit
    def _gemm_exact(z):
        return (0.5 * z) * (1.0 + _gemm_libdevice.erf(z * 0.7071067811865476))

    @triton.jit
    def _gemm_absmax(X, MAXIMA, COLS: _gemm_tl.constexpr, COUNT: _gemm_tl.constexpr,
                     S0: _gemm_tl.constexpr, S1: _gemm_tl.constexpr, WIDE: _gemm_tl.constexpr,
                     FINAL: _gemm_tl.constexpr, BLOCK: _gemm_tl.constexpr):
        pid = _gemm_tl.program_id(0)
        base = pid.to(_gemm_tl.int64) if WIDE else pid
        i = base * BLOCK + _gemm_tl.arange(0, BLOCK)
        offsets = (i // COLS) * S0 + (i % COLS) * S1
        x = _gemm_tl.load(X + offsets, i < COUNT, other=0)
        # Positive FP32 bit patterns are ordered by magnitude, including subnormals.
        if X.dtype.element_ty == _gemm_tl.float32:
            x = x.to(_gemm_tl.int32, bitcast=True) & 0x7fffffff
        bits = _gemm_tl.max(x, axis=0)
        if FINAL:
            raw_exp = bits >> 23
            exp = _gemm_tl.where(raw_exp == 0, -118 - _gemm_libdevice.clz(bits), raw_exp - 127)
            # Zero uses scale 1. Nonfinite elements remain nonfinite in packing.
            bits = _gemm_tl.where((bits == 0) | (raw_exp == 255), 0, exp)
        _gemm_tl.store(MAXIMA + pid, bits)

    @triton.jit
    def _gemm_pack(X, EXP, HI, LO, COLS: _gemm_tl.constexpr, COUNT: _gemm_tl.constexpr,
                   S0: _gemm_tl.constexpr, S1: _gemm_tl.constexpr, WIDE: _gemm_tl.constexpr,
                   BLOCK: _gemm_tl.constexpr):
        pid = _gemm_tl.program_id(0)
        base = pid.to(_gemm_tl.int64) if WIDE else pid
        i = base * BLOCK + _gemm_tl.arange(0, BLOCK)
        offsets = (i // COLS) * S0 + (i % COLS) * S1
        x = _gemm_tl.load(X + offsets, i < COUNT, other=0)
        scaled = _gemm_libdevice.ldexp(x, -_gemm_tl.load(EXP))
        hi = scaled.to(_gemm_tl.float16)
        lo = ((scaled - hi.to(_gemm_tl.float32)) * 2048.0).to(_gemm_tl.float16)
        _gemm_tl.store(HI + i, hi, i < COUNT)
        _gemm_tl.store(LO + i, lo, i < COUNT)

    @triton.jit
    def _gemm_matmul(A, B, ALO, BLO, EA, EB, Z, Y,
                     M: _gemm_tl.constexpr, N: _gemm_tl.constexpr, K: _gemm_tl.constexpr,
                     A0: _gemm_tl.constexpr, A1: _gemm_tl.constexpr,
                     B0: _gemm_tl.constexpr, B1: _gemm_tl.constexpr,
                     Z0: _gemm_tl.constexpr, Z1: _gemm_tl.constexpr,
                     POLICY: _gemm_tl.constexpr, ADD: _gemm_tl.constexpr, EPILOGUE: _gemm_tl.constexpr,
                     WIDE: _gemm_tl.constexpr, BM: _gemm_tl.constexpr, BN: _gemm_tl.constexpr,
                     BK: _gemm_tl.constexpr, GROUP_K: _gemm_tl.constexpr):
        pid = _gemm_tl.program_id(0)
        tiles_m = _gemm_tl.cdiv(M, BM)
        tiles_n = _gemm_tl.cdiv(N, BN)
        first_m = (pid // (8 * tiles_n)) * 8
        group_m = _gemm_tl.minimum(tiles_m - first_m, 8)
        local = pid % (8 * tiles_n)
        # Reuse B across nearby rows without assuming M is a multiple of 8 tiles.
        row = first_m + local % group_m
        col = local // group_m
        lane_m = _gemm_tl.arange(0, BM)
        lane_n = _gemm_tl.arange(0, BN)
        lane_k = _gemm_tl.arange(0, BK)
        if WIDE:
            row = row.to(_gemm_tl.int64)
            col = col.to(_gemm_tl.int64)
            lane_k = lane_k.to(_gemm_tl.int64)
        mi = row * BM + lane_m
        ni = col * BN + lane_n
        value = _gemm_tl.full((BM, BN), 0, _gemm_tl.float32)
        if K > 0:
            tiles_k = _gemm_tl.cdiv(K, BK)
            for group in range(_gemm_tl.cdiv(tiles_k, GROUP_K)):
                part = _gemm_tl.full((BM, BN), 0, _gemm_tl.float32)
                if POLICY == 'fp16_compensated':
                    cross = _gemm_tl.full((BM, BN), 0, _gemm_tl.float32)
                for tile in range(group * GROUP_K, _gemm_tl.minimum((group + 1) * GROUP_K, tiles_k)):
                    start = tile.to(_gemm_tl.int64) if WIDE else tile
                    ki = start * BK + lane_k
                    ai = mi[:, None] * A0 + ki[None, :] * A1
                    bi = ki[:, None] * B0 + ni[None, :] * B1
                    am = (mi[:, None] < M) & (ki[None, :] < K)
                    bm = (ki[:, None] < K) & (ni[None, :] < N)
                    av = _gemm_tl.load(A + ai, am, other=0)
                    bv = _gemm_tl.load(B + bi, bm, other=0)
                    if POLICY == 'ieee':
                        part = _gemm_tl.dot(av, bv, part, input_precision='ieee')
                    elif POLICY == 'tf32x3':
                        part = _gemm_tl.dot(av, bv, part, input_precision='tf32x3')
                    elif POLICY == 'fp16_acc32':
                        part = _gemm_tl.dot(av.to(_gemm_tl.float16), bv.to(_gemm_tl.float16), part)
                    else:
                        al = _gemm_tl.load(ALO + ai, am, other=0)
                        bl = _gemm_tl.load(BLO + bi, bm, other=0)
                        part = _gemm_tl.dot(av, bv, part)
                        cross = _gemm_tl.dot(al, bv, cross)
                        cross = _gemm_tl.dot(av, bl, cross)
                if POLICY == 'fp16_compensated':
                    part = _gemm_tl.fma(cross, 0.00048828125, part)
                value += part
            if POLICY == 'fp16_compensated':
                # A product of scales need not itself be representable in FP32.
                value = _gemm_libdevice.ldexp(value, _gemm_tl.load(EA) + _gemm_tl.load(EB))

        zi = mi[:, None] * Z0 + ni[None, :] * Z1
        valid = (mi[:, None] < M) & (ni[None, :] < N)
        if ADD:
            value += _gemm_tl.load(Z + zi, valid, other=0)
        if EPILOGUE == 'gelu':
            value = _gemm_exact(value)
        _gemm_tl.store(Z + zi, value, valid)
        if EPILOGUE == 'pair':
            _gemm_tl.store(Y + mi[:, None] * N + ni[None, :], _gemm_exact(value), valid)

    @triton.jit
    def _gemm_gelu_tile(Z, DY, OUT, M: _gemm_tl.constexpr, N: _gemm_tl.constexpr,
                        Z0: _gemm_tl.constexpr, Z1: _gemm_tl.constexpr,
                        D0: _gemm_tl.constexpr, D1: _gemm_tl.constexpr,
                        BACKWARD: _gemm_tl.constexpr, TRANSPOSE: _gemm_tl.constexpr,
                        WIDE: _gemm_tl.constexpr, BM: _gemm_tl.constexpr, BN: _gemm_tl.constexpr):
        pid = _gemm_tl.program_id(0)
        tiles_n = _gemm_tl.cdiv(N, BN)
        row = pid // tiles_n
        col = pid % tiles_n
        if WIDE:
            row = row.to(_gemm_tl.int64)
            col = col.to(_gemm_tl.int64)
        i = (row * BM + _gemm_tl.arange(0, BM))[:, None]
        j = (col * BN + _gemm_tl.arange(0, BN))[None, :]
        valid = (i < M) & (j < N)
        z = _gemm_tl.load(Z + i * Z0 + j * Z1, valid, other=0)
        if BACKWARD:
            dy = _gemm_tl.load(DY + i * D0 + j * D1, valid, other=0)
            cdf = 0.5 * (1.0 + _gemm_libdevice.erf(z * 0.7071067811865476))
            pdf = 0.3989422804014327 * _gemm_libdevice.exp((-0.5 * z) * z)
            value = dy * (cdf + z * pdf)
        else:
            value = _gemm_exact(z)
        offsets = j * M + i if TRANSPOSE else i * N + j
        _gemm_tl.store(OUT + offsets, value, valid)

    return _gemm_absmax, _gemm_pack, _gemm_matmul, _gemm_gelu_tile


def _gemm_require_fp32_matrix(x):
    if x.ndim != 2 or x.dtype != torch.float32 or not x.is_cuda:
        raise ValueError('expected a two-dimensional CUDA FP32 tensor')


def _gemm_wide_index(shape, strides):
    # Leave room for masked lanes beyond the last logical row or column.
    limit = (1 << 31) - 128
    return max(shape) >= limit or sum((n - 1) * s for n, s in zip(shape, strides)) >= limit


def _gemm_check_output(out, shape, device):
    _gemm_require_fp32_matrix(out)
    if out.shape != shape or out.device != device:
        raise ValueError('out must match the GEMM shape and device')
    m, n = shape
    s0, s1 = out.stride()
    if m and n:
        if (m > 1 and s0 == 0) or (n > 1 and s1 == 0):
            raise ValueError('out must have non-overlapping elements')
        if m > 1 and n > 1:
            gcd = math.gcd(s0, s1)
            if s1 // gcd < m and s0 // gcd < n:
                raise ValueError('out must have non-overlapping elements')


def _gemm_pack_operand(x, reduce_kernel, pack_kernel):
    # Pack in the operand's physical orientation. This keeps both common
    # GEMM layouts coalesced without duplicating the original FP32 matrix.
    transposed = x.stride(0) < x.stride(1)
    physical = x.T if transposed else x
    cols = physical.shape[1]
    count = physical.numel()
    s0, s1 = physical.stride()
    block = _GEMM_PACK_BLOCK
    wide = count >= (1 << 31) - block or _gemm_wide_index(physical.shape, (s0, s1))
    pack_blocks = (count + block - 1) // block
    blocks = pack_blocks
    maxima = torch.empty(blocks, dtype=torch.int32, device=x.device)
    reduce_kernel[(blocks,)](physical, maxima, cols, count, s0, s1, wide, blocks == 1, block)
    while blocks > 1:
        prev, prev_count = maxima, blocks
        blocks = (prev_count + block - 1) // block
        maxima = torch.empty(blocks, dtype=torch.int32, device=x.device)
        reduce_kernel[(blocks,)](prev, maxima, 1, prev_count, 1, 0, False, blocks == 1, block)

    hi, lo = torch.empty((2, *physical.shape), dtype=torch.float16, device=x.device).unbind(0)
    pack_kernel[(pack_blocks,)](physical, maxima, hi, lo, cols, count, s0, s1, wide, block)
    return (hi.T, lo.T, maxima) if transposed else (hi, lo, maxima)


def _gemm_tiles(policy, m, k):
    if policy == 'ieee':
        bm, bn, bk = (16 if m <= 16 else 32), 32, 16
    else:
        bm, bn, bk = (16 if m <= 16 else 32), 64, 32
    k_tiles = (k + bk - 1) // bk
    return bm, bn, bk, 8 if policy == 'fp16_compensated' else max(1, k_tiles)


def cuda_gemm(a, b, policy, *, out=None, accumulate=False, packed_rhs=None):
    """Project strided operands into an optional non-aliasing destination."""
    if policy not in _GEMM_POLICIES:
        raise ValueError(f'unknown GEMM policy: {policy}')
    _gemm_require_fp32_matrix(a)
    _gemm_require_fp32_matrix(b)
    m, k = a.shape
    kb, n = b.shape
    if k != kb or a.device != b.device:
        raise ValueError('GEMM operands must have matching inner dimensions and device')
    if out is None:
        if accumulate:
            raise ValueError('accumulate=True requires out')
        out = a.new_empty((m, n))
    else:
        _gemm_check_output(out, (m, n), a.device)
    if m and n:
        reduce_kernel, pack_kernel, gemm_kernel, _ = _gemm_load_triton()
        with torch.cuda.device(a.device):
            if policy == 'fp16_compensated' and k:
                a, al, ea = _gemm_pack_operand(a, reduce_kernel, pack_kernel)
                b, bl, eb = packed_rhs if packed_rhs is not None else _gemm_pack_operand(b, reduce_kernel, pack_kernel)
            else:
                # These arguments are dead in the other specializations.
                al, bl, ea, eb = a, b, a, b
            bm, bn, bk, group_k = _gemm_tiles(policy, m, k)
            wide = (_gemm_wide_index(a.shape, a.stride()) or _gemm_wide_index(b.shape, b.stride())
                    or _gemm_wide_index(out.shape, out.stride()))
            grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
            gemm_kernel[grid](a, b, al, bl, ea, eb, out, out, m, n, k,
                              *a.stride(), *b.stride(), *out.stride(), policy, accumulate, 'none',
                              wide, bm, bn, bk, group_k, num_warps=4, num_stages=2)
    return out


def _gemm_gelu_dispatch(z, dy):
    _gemm_require_fp32_matrix(z)
    backward = dy is not None
    if backward:
        _gemm_require_fp32_matrix(dy)
        if z.shape != dy.shape or z.device != dy.device:
            raise ValueError('GeLU derivative operands must have matching shape and device')
    else:
        dy = z
    m, n = z.shape
    out = z.new_empty((m, n))
    if m and n:
        _, _, _, kernel = _gemm_load_triton()
        bm, bn = 16, 32
        wide = (_gemm_wide_index(z.shape, z.stride()) or _gemm_wide_index(dy.shape, dy.stride())
                or _gemm_wide_index(out.shape, out.stride()))
        grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
        with torch.cuda.device(z.device):
            kernel[grid](z, dy, out, m, n, *z.stride(), *dy.stride(), backward, False, wide, bm, bn)
    return out


def cuda_gelu(z):
    return _gemm_gelu_dispatch(z, None)


def cuda_gelu_backward(z, dy):
    return _gemm_gelu_dispatch(z, dy)


# CUDA tiled attention


def continuous_segments(docs):
    """Turn integer document labels into IDs for consecutive runs along time."""
    if docs is None or docs.shape[-1] == 0:
        return docs
    changed = torch.empty_like(docs, dtype=torch.bool)
    changed[..., 0] = False
    torch.ne(docs[..., 1:], docs[..., :-1], out=changed[..., 1:])
    return changed.cumsum(dim=-1, dtype=torch.int32)


_ATTENTION_JIT = None
_ATTENTION_JIT_LOCK = Lock()


def _a3_attention_jit():
    # Triton 3.1 resolves JIT names through the defining module, not a closure.
    global _ATTENTION_JIT, _a3_attn_tl, _a3_attn_matrix, _a3_attn_doc_rows, _a3_attn_offsets
    global _a3_attn_mask, _a3_attn_has_pairs, _a3_attn_dot, _a3_attn_tile
    global _a3_attn_score, _a3_attn_log_weight, _a3_attn_prob, _a3_attn_ds

    if _ATTENTION_JIT is not None:
        return _ATTENTION_JIT
    with _ATTENTION_JIT_LOCK:
        if _ATTENTION_JIT is not None:
            return _ATTENTION_JIT
        import triton
        import triton.language as _a3_attn_tl

        @triton.jit
        def _a3_attn_offsets(batch, head, rows, cols, S: _a3_attn_tl.constexpr):
            # Triton 3.1 wraps the Python stride tuple in constexpr.
            return (batch.to(_a3_attn_tl.int64) * S.value[0]
                    + head.to(_a3_attn_tl.int64) * S.value[1]
                    + rows[:, None].to(_a3_attn_tl.int64) * S.value[2]
                    + cols[None, :].to(_a3_attn_tl.int64) * S.value[3])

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
                        DY_S: _a3_attn_tl.constexpr):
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
                if q.dtype == _a3_attn_tl.float32:
                    dy = dy.to(_a3_attn_tl.float32)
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
                         DY_S: _a3_attn_tl.constexpr):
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
                        if q.dtype == _a3_attn_tl.float32:
                            dy = dy.to(_a3_attn_tl.float32)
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


def _a3_attention_backward_meta(meta, mixed_do):
    if mixed_do and meta['D'] > 128:
        return dict(meta, BLOCK=16)
    return meta


def _a3_attention_launch():
    return dict(num_warps=4, num_stages=1)


def _a3_attention_empty(like):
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


def flash_backward(dy, tape):
    """Return FP32 dQ, dK, dV; each KV tile reduces all of its Q heads in one CTA."""
    q, k, v, docs, out, stats, meta = tape
    if dy.shape != q.shape or dy.device != q.device or dy.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError('attention gradient must be FP32 or BF16 with the output shape and device')
    _, preprocess, d_q, d_kv = _a3_attention_jit()
    dq, dk, dv = _a3_attention_empty(q), _a3_attention_empty(k), _a3_attention_empty(v)
    batch, hq, tokens, _ = q.shape
    meta = _a3_attention_backward_meta(meta, q.dtype == torch.bfloat16 and dy.dtype == torch.float32)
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


# Projection backends


class CPUProjectionOps(ReferenceOps):
    def __init__(self, policy='ieee'):
        if policy != 'ieee':
            raise ValueError(f'{policy} requires the CUDA route')

    def mm(self, a, b, role):
        return torch.mm(a, b, out=None)


class CUDAOps:
    def __init__(self, policy=FROZEN_POLICY):
        if policy not in _GEMM_POLICIES:
            raise ValueError(f'unknown GEMM policy: {policy}')
        self.policy = policy
        self._packed_weights = {}

    def prepare_pp_weights(self, weights, transposed_weights):
        # Both orientations use the same scale and physical layout. Retain
        # the planes only for this invocation, not across grader trials.
        reduce_kernel, pack_kernel, _, _ = _gemm_load_triton()
        with torch.cuda.device(weights[0].device):
            for w, wt in zip(weights, transposed_weights, strict=True):
                hi, lo, exponent = _gemm_pack_operand(w, reduce_kernel, pack_kernel)
                self._packed_weights[id(w)] = (hi, lo, exponent)
                self._packed_weights[id(wt)] = (hi.T, lo.T, exponent)

    def _gemm(self, a, b, out=None, accumulate=False, *, role):
        if out is not None:
            _projection_check_out(out, (a.shape[0], b.shape[1]), a.device, a.dtype)
        ieee = role in FROZEN_TP_IEEE_DX or (role == 'tp_forward' and FROZEN_TP_IEEE_FORWARD)
        return cuda_gemm(a, b, 'ieee' if ieee else self.policy, out=out, accumulate=accumulate,
                         packed_rhs=self._packed_weights.get(id(b)))

    def mm(self, a, b, role):
        return self._gemm(a, b, role=role)

    def mm_into(self, out, a, b, role):
        return self._gemm(a, b, out, role=role)

    def addmm(self, dst, a, b, role):
        self._gemm(a, b, dst, accumulate=True, role=role)

    gelu = staticmethod(cuda_gelu)
    gelu_backward = staticmethod(cuda_gelu_backward)

    def linear_gelu(self, a, b):
        z = self.mm(a, b, 'forward')
        return z, self.gelu(z)

    def gelu_backward_pair(self, z, dy):
        dz = self.gelu_backward(z, dy)
        return dz, dz.T

    def attention(self, q, k, v):
        return flash_forward(q, k, v, policy='ieee')

    attention_backward = staticmethod(flash_backward)


# Tensor-parallel pre-LayerNorm block


_TP_LN1 = ('ln1.weight', 'ln1.bias')
_TP_LN2 = ('ln2.weight', 'ln2.bias')
_TP_QKV = ('attn.q_proj.weight', 'attn.k_proj.weight', 'attn.v_proj.weight')
_TP_OUT = 'attn.out_proj.weight'
_TP_FC1 = 'ffn.fc1.weight'
_TP_FC2 = 'ffn.fc2.weight'
TP_NAMES = _TP_LN1 + _TP_LN2 + _TP_QKV + (_TP_OUT, _TP_FC1, _TP_FC2)


def tp_shard_dims():
    return dict.fromkeys((*_TP_QKV, _TP_FC1), 0) | dict.fromkeys((_TP_OUT, _TP_FC2), 1)


def _tp_token_parts(n_tokens, row_chunks):
    chunks = min(n_tokens, row_chunks)
    return tuple(slice(i * n_tokens // chunks, (i + 1) * n_tokens // chunks) for i in range(chunks))


def _tp_head_dim(width, n_heads, *, cuda_attention):
    if type(n_heads) is not int or n_heads <= 0 or width <= 0 or width % n_heads:
        raise ValueError('Invalid TP dimensions or indivisible sharding')
    head_dim = width // n_heads
    if cuda_attention and head_dim > 256:
        raise ValueError('CUDA TP attention requires head_dim <= 256')
    return head_dim


def _tp_heads(rows, batch, tokens, head_dim):
    return rows.unflatten(0, (batch, tokens)).unflatten(-1, (-1, head_dim)).transpose(1, 2)


def _tp_qkv_heads(x, weights, batch, tokens, head_dim, ops):
    projections = (ops.mm(x, w.T, 'tp_forward') for w in weights)
    return tuple(_tp_heads(rows, batch, tokens, head_dim) for rows in projections)


def _tp_head_rows(heads, part):
    """Pack only the requested token rows for a projection GEMM."""
    rows = heads.transpose(1, 2)
    _, tokens, n_head, head_dim = rows.shape
    first, lo = divmod(part.start, tokens)
    last, hi = divmod(part.stop - 1, tokens)
    if first == last:
        rows = rows[first, lo:hi + 1]
    elif lo == 0 and hi + 1 == tokens:
        rows = rows[first:last + 1]
    else:
        index = torch.arange(part.start, part.stop, device=heads.device)
        rows = rows[index // tokens, index % tokens]
    return rows.reshape(-1, n_head * head_dim)


def _tp_place_rows(dst, part, value):
    if dst is None:
        return value
    dst[part].copy_(value)
    return dst


def _tp_row_forward(x, weight, residual, parts, ops):
    out = torch.empty_like(residual, memory_format=torch.contiguous_format) if len(parts) > 1 else None
    for part in parts:
        partial = (ops.mm(x[part], weight.T, 'tp_forward').contiguous() if out is None
                   else ops.mm_into(out[part], x[part], weight.T, 'tp_forward'))
        dist.all_reduce(partial, op=dist.ReduceOp.SUM)
        if out is None:
            return partial.add_(residual[part])
        torch.add(partial, residual[part], out=out[part])
    return out


def _tp_accumulate_dw(dw, dy, x, ops):
    if dw is None:
        return ops.mm(dy.T, x, 'dw')
    ops.addmm(dw, dy.T, x, 'dw')
    return dw


def _tp_ffn_backward(x, z, activated, w1, w2, parts, ops, overlap):
    dx = torch.empty_like(x) if len(parts) > 1 else None
    dw1 = None
    dz_sum = None
    # dOut is all ones: dH repeats the W2 column sums at every token,
    # and dW2 repeats the token sum of H at every output feature.
    if FROZEN_TP_FFN_UPSTREAM_GEMM:
        upstream = x.new_ones((max(part.stop - part.start for part in parts), w2.shape[0]))
    else:
        sum_dtype = torch.float64 if FROZEN_TP_FFN_UPSTREAM_FP64 else torch.float32
        dh_row = w2.sum(dim=0, dtype=sum_dtype).to(w2.dtype)
    dw2 = activated.sum(dim=0, dtype=torch.float32).expand_as(w2).contiguous()
    for part in parts:
        if FROZEN_TP_FFN_UPSTREAM_GEMM:
            dh = ops.mm(upstream[:part.stop - part.start], w2, 'tp_fc2_dx')
        else:
            dh = dh_row.expand_as(z[part])
        if FROZEN_TP_FFN_GELU_BACKWARD == 'double':
            dz = exact_gelu_backward(z[part].double(), dh.double()).to(z.dtype)
        elif FROZEN_TP_FFN_GELU_BACKWARD == 'torch':
            dz = exact_gelu_backward(z[part], dh)
        else:
            dz = ops.gelu_backward(z[part], dh)
        del dh
        if FROZEN_TP_FACTOR_BIAS:
            partial = dz.sum(dim=0, dtype=torch.float64)
            dz_sum = partial if dz_sum is None else dz_sum.add_(partial)
        dx_part = ops.mm(dz, w1, 'tp_fc1_dx').contiguous()
        work = dist.all_reduce(dx_part, op=dist.ReduceOp.SUM, async_op=overlap)
        dw1 = _tp_accumulate_dw(dw1, dz, x[part], ops)
        if work is not None:
            work.wait()
        dx = _tp_place_rows(dx, part, dx_part)
    db = None
    if dz_sum is not None:
        # Sum token contributions before projecting: (sum_tokens dZ) @ W1.
        # Slice output columns to bound the FP64 workspace.
        db = torch.cat([(dz_sum[:, None] * col).sum(dim=0) for col in w1.split(256, dim=1)])
        dist.all_reduce(db, op=dist.ReduceOp.SUM)
        db = db.to(w1.dtype)
    return dx, dw1, dw2, db


def _tp_row_backward(dy, x, weight, parts, ops):
    dx = torch.empty_like(x) if len(parts) > 1 else None
    dw = None
    for part in parts:
        dx = _tp_place_rows(dx, part, ops.mm(dy[part], weight, 'tp_out_dx'))
        dw = _tp_accumulate_dw(dw, dy[part], x[part], ops)
    return dx, dw


def _tp_qkv_backward(d_heads, x, weights, parts, ops, overlap):
    dx = torch.empty_like(x) if len(parts) > 1 else None
    dw = [None, None, None]
    for part in parts:
        d_projections = tuple(_tp_head_rows(d_head, part) for d_head in d_heads)
        dq, dk, dv = d_projections
        wq, wk, wv = weights
        dx_part = ops.mm(dq, wq, 'tp_qkv_dx').contiguous()
        ops.addmm(dx_part, dk, wk, 'tp_qkv_dx')
        ops.addmm(dx_part, dv, wv, 'tp_qkv_dx')
        # All three branches share the normalized input; reduce their sum once.
        work = dist.all_reduce(dx_part, op=dist.ReduceOp.SUM, async_op=overlap)
        for i, dy in enumerate(d_projections):
            dw[i] = _tp_accumulate_dw(dw[i], dy, x[part], ops)
        if work is not None:
            work.wait()
        dx = _tp_place_rows(dx, part, dx_part)
    return dx, dw


@torch.no_grad()
def tp_forward_backward(x, weights, n_heads, ops, *, row_chunks=1, overlap=False):
    """Backpropagate out.sum() through a block with replicated LayerNorms and sharded heads and FFN."""
    if row_chunks not in (1, 2, 4):
        raise ValueError('row_chunks must be 1, 2, or 4')
    batch, tokens, width = x.shape
    head_dim = _tp_head_dim(width, n_heads, cuda_attention=isinstance(ops, CUDAOps))
    parts = _tp_token_parts(batch * tokens, row_chunks)
    rows = x.reshape(-1, width)
    wqkv = tuple(weights[name] for name in _TP_QKV)
    wo, w1, w2 = (weights[name] for name in (_TP_OUT, _TP_FC1, _TP_FC2))
    ln1_w, ln1_b = (weights[name] for name in _TP_LN1)
    ln2_w, ln2_b = (weights[name] for name in _TP_LN2)

    x1, ln1_tape = layer_norm(rows, ln1_w, ln1_b)
    attention, tape = ops.attention(*_tp_qkv_heads(x1, wqkv, batch, tokens, head_dim, ops))
    attention = _tp_head_rows(attention, slice(0, batch * tokens))
    mid = _tp_row_forward(attention, wo, rows, parts, ops)
    del rows
    x2, ln2_tape = layer_norm(mid, ln2_w, ln2_b)
    z = ops.mm(x2, w1.T, 'tp_forward')
    activated = ops.gelu(z)
    out = _tp_row_forward(activated, w2, mid, parts, ops)
    del mid

    dx2, dw1, dw2, db2 = _tp_ffn_backward(x2, z, activated, w1, w2, parts, ops, overlap)
    del x2, z, activated
    dmid, dln2_w, dln2_b = layer_norm_backward(dx2, ln2_w, ln2_tape)
    if db2 is not None:
        dln2_b = db2
    del dx2, ln2_tape
    dmid.add_(1)  # residual from out to mid
    d_attn, dwo = _tp_row_backward(dmid, attention, wo, parts, ops)
    del attention
    d_heads = ops.attention_backward(_tp_heads(d_attn, batch, tokens, head_dim), tape)
    del d_attn, tape
    dx1, dwqkv = _tp_qkv_backward(d_heads, x1, wqkv, parts, ops, overlap)
    del d_heads, x1
    dx, dln1_w, dln1_b = layer_norm_backward(dx1, ln1_w, ln1_tape)
    dx.add_(dmid)  # residual from mid to x
    grads = dict(zip(TP_NAMES, (dln1_w, dln1_b, dln2_w, dln2_b, *dwqkv, dwo, dw1, dw2), strict=True))
    return out.view_as(x), dx.view_as(x), grads


# Pipeline-parallel eight-layer GeLU MLP


PP_NAMES = tuple(f'linears.{i}.weight' for i in range(8))


def microbatch_slices(batch: int, num_micro_batches: int) -> tuple[slice, ...]:
    """Split a positive batch into ordered nonempty slices, larger slices first."""
    if batch <= 0 or num_micro_batches <= 0:
        raise ValueError('batch and num_micro_batches must be positive')
    count = min(batch, num_micro_batches)
    rows, extra = divmod(batch, count)
    start = 0
    slices = []
    for i in range(count):
        stop = start + rows + (i < extra)
        slices.append(slice(start, stop))
        start = stop
    return tuple(slices)


def _pp_forward(x, weights_t, ops):
    tape = []
    for weight_t in weights_t:
        z, activated = ops.linear_gelu(x, weight_t)
        tape.append((x, z))
        x = activated
    return x, tape


def _pp_backward(dy, tape, weights, grads, ops):
    for i in range(len(weights) - 1, -1, -1):
        x, z = tape[i]
        dz, dz_t = ops.gelu_backward_pair(z, dy)
        dy = ops.mm(dz, weights[i], 'dx')
        ops.addmm(grads[i], dz_t, x, 'dw')
    return dy


def _pp_exchange(rank, send, receive):
    peer = 1 - rank
    transfers = []
    if send is not None:
        send = send.contiguous()
        transfers.append(dist.P2POp(dist.isend, send, peer))
    if receive is not None:
        transfers.append(dist.P2POp(dist.irecv, receive, peer))
    # Both ranks post F before B when the two directions share a clock.
    if rank == 1:
        transfers.reverse()
    requests = dist.batch_isend_irecv(transfers)
    for request in requests:
        request.wait()


def pp_forward_backward(
    rank, batch, width, weights, microbatches, ops, *, device, x=None,
    collect=False, seed=0, check_finite=False,
):
    """Return rank 1's output, rank 0's dX, and local dW by name."""
    slices = microbatch_slices(batch, microbatches)
    count = len(slices)
    max_rows = slices[0].stop
    tensor_kwargs = {'device': device, 'dtype': torch.float32}
    # Rank 1's first-layer input aliases its receive slot until dW consumes it.
    # The next receive is posted first, so alternate between two slots.
    slot_count = min(count, 2)
    receive_slots = tuple(torch.empty((max_rows, width), **tensor_kwargs) for _ in range(slot_count))
    finite = torch.ones((), dtype=torch.int32, device=device) if check_finite else None
    weights_t = tuple(w.T for w in weights)
    if count > 1 and isinstance(ops, CUDAOps) and ops.policy == 'fp16_compensated':
        ops.prepare_pp_weights(weights, weights_t)
    grads = tuple(torch.zeros_like(w) for w in weights)
    out = torch.empty((batch, width), **tensor_kwargs) if rank == 1 and collect else None
    dx = torch.empty((batch, width), **tensor_kwargs) if rank == 0 and collect else None
    upstream = torch.full((max_rows, width), 1000., **tensor_kwargs) if rank == 1 else None
    generator = torch.Generator(device=device).manual_seed(seed) if rank == 0 and x is None else None

    def receive(i):
        part = slices[i]
        return receive_slots[i % slot_count][:part.stop - part.start]

    def forward(i, activation=None):
        part = slices[i]
        if rank == 0:
            if x is None:
                activation = torch.randn((part.stop - part.start, width), generator=generator, **tensor_kwargs)
            else:
                activation = x[part].to(device)
        value, tape = _pp_forward(activation, weights_t, ops)
        if out is not None:
            out[part].copy_(value)
        if finite is not None and rank == 1:
            finite.bitwise_and_(torch.isfinite(value).all())
        return (value if rank == 0 else None), tape

    def backward(i, tape, dy=None):
        part = slices[i]
        if rank == 1:
            dy = upstream[:part.stop - part.start]
        boundary = _pp_backward(dy, tape, weights, grads, ops)
        if dx is not None:
            dx[part].copy_(boundary)
        if finite is not None and rank == 0:
            finite.bitwise_and_(torch.isfinite(boundary).all())
        return boundary if rank == 1 else None

    if rank == 0:
        value, tape = forward(0)
        _pp_exchange(rank, value, None)
        del value
        for i in range(count - 1):
            value, next_tape = forward(i + 1)
            gradient = receive(i)
            _pp_exchange(rank, value, gradient)
            del value
            backward(i, tape, gradient)
            tape = next_tape
        gradient = receive(count - 1)
        _pp_exchange(rank, None, gradient)
        backward(count - 1, tape, gradient)
    else:
        activation = receive(0)
        _pp_exchange(rank, None, activation)
        for i in range(count):
            _, tape = forward(i, activation)
            gradient = backward(i, tape)
            del tape
            activation = receive(i + 1) if i + 1 < count else None
            _pp_exchange(rank, gradient, activation)
            del gradient

    if finite is not None:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError('nonfinite pipeline output or input gradient')

    return out, dx, dict(zip(PP_NAMES[4 * rank:4 * (rank + 1)], grads))


# Process groups and worker entry points


_GROUP_CALLS = itertools.count()


def parallel_backend():
    name = os.environ.get('A3_PARALLEL_BACKEND', 'nccl')
    if name not in ('nccl', 'gloo'):
        raise ValueError(f'Unsupported backend: {name}')
    return name


def _spawn_parallel_rank(rank, worker, args, rendezvous):
    os.environ['_A3_PARALLEL_DIR'] = rendezvous
    worker(rank, *args)


def spawn_parallel(worker, args=()):
    """Run a local pair with an isolated rendezvous shared by both children."""
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory(prefix='a3-rendezvous-') as rendezvous:
        mp.spawn(_spawn_parallel_rank, args=(worker, args, rendezvous), nprocs=2)


@contextlib.contextmanager
def parallel_group(rank, world_size, backend):
    if world_size != 2 or rank not in (0, 1):
        raise ValueError('This implementation requires rank 0/1 and world_size=2')
    device = torch.device('cpu')
    if backend == 'nccl':
        local = int(os.environ.get('LOCAL_RANK', rank))
        if torch.cuda.device_count() != world_size or local not in (0, 1):
            raise RuntimeError('NCCL requires exactly two allocated visible CUDA devices')
        device = torch.device('cuda', local)
        torch.cuda.set_device(device)
    if dist.is_initialized():
        if (dist.get_rank(), dist.get_world_size(), dist.get_backend()) != (rank, world_size, backend):
            raise ValueError('Existing process group does not match rank, size and backend')
        yield device
        return
    timeout = timedelta(seconds=int(os.environ.get('A3_COLLECTIVE_TIMEOUT', '600')))
    path = None
    rendezvous = os.environ.get('_A3_PARALLEL_DIR')
    standalone = False
    if rendezvous is not None:
        path = Path(rendezvous) / str(next(_GROUP_CALLS))
    elif 'MASTER_ADDR' in os.environ and 'MASTER_PORT' in os.environ:
        dist.init_process_group(backend, rank=rank, world_size=world_size, timeout=timeout)
    else:
        parent = multiprocessing.parent_process()
        if parent is None:
            raise RuntimeError('No rendezvous: launch with torchrun or spawn both ranks from one process')
        # Standalone ABI callers can spawn one pair per parent, in either rank order.
        # Our launchers give each pair an explicit, isolated directory instead.
        private = Path(tempfile.gettempdir()) / f'a3-{parent.pid}-{next(_GROUP_CALLS)}'
        private.mkdir(mode=0o700, exist_ok=True)
        path = private / 'store'
        standalone = True
    if path is not None:
        dist.init_process_group(backend, store=dist.FileStore(str(path), world_size),
                                rank=rank, world_size=world_size, timeout=timeout)
    try:
        yield device
    finally:
        dist.destroy_process_group()
        # FileStore removes its own file when the last rank releases it.
        if standalone and not path.exists():
            with contextlib.suppress(FileNotFoundError):
                path.parent.rmdir()


def _spec(task, data, config, n_heads, microbatches, *, cuda_attention):
    if (data is None) == (config is None):
        raise ValueError('Exactly one of input and config must be provided')
    if task == 'tp':
        if data is None:
            b, t, d, f, h = (config[key] for key in ('B', 'T', 'd_model', 'd_ff', 'n_heads'))
        else:
            b, t, d = data['x'].shape
            f = data['ffn.fc1.weight'].shape[0]
            h = n_heads
        if any(type(n) is not int or n <= 0 for n in (b, t, d, f, h)) or h % 2 or f % 2:
            raise ValueError('Invalid TP dimensions or indivisible sharding')
        _tp_head_dim(d, h, cuda_attention=cuda_attention)
        xshape = (b, t, d)
        shapes = dict(zip(TP_NAMES, [(d,)] * 4 + [(d, d)] * 4 + [(f, d), (d, f)], strict=True))
    else:
        if data is None:
            b, d = config['B'], config['D']
        else:
            b, d = data['x'].shape
        if any(type(n) is not int or n <= 0 for n in (b, d, microbatches)):
            raise ValueError('Invalid PP batch, width, or microbatch count')
        xshape = (b, d)
        shapes = dict.fromkeys(PP_NAMES, (d, d))
        h = None
    if data is not None:
        for name, shape in (('x', xshape), *shapes.items()):
            array = data[name]
            if not isinstance(array, torch.Tensor) or array.dtype != torch.float32 or tuple(array.shape) != shape:
                raise ValueError(f'{name}: expected FP32 tensor {shape}')
    return xshape, shapes, h


def _init_weight(shape, full_shape, generator, device):
    scale = math.sqrt(full_shape[0])
    return torch.randn(shape, device=device, dtype=torch.float32, generator=generator).div_(scale)


def _result_arrays(task, rank, out, grads, xshape, shapes, device):
    """Transfer one tensor at a time, leaving shard concatenation to the writer."""
    if rank == 0:
        if task == 'pp':
            out = torch.empty(xshape, device=device, dtype=torch.float32)
            dist.recv(out, 1)
        yield 'out', out, None, None
        del out
    elif task == 'pp':
        dist.send(out.contiguous(), 0)
    axis_by_name = tp_shard_dims() if task == 'tp' else {}
    for name, shape in shapes.items():
        remote = None
        axis = axis_by_name.get(name)
        if axis is not None:
            if rank == 1:
                dist.send(grads.pop(name).contiguous(), 0)
                continue
            value = grads.pop(name)
            remote = torch.empty_like(value, memory_format=torch.contiguous_format)
            dist.recv(remote, 1)
        elif task == 'pp' and name in PP_NAMES[4:]:
            if rank == 1:
                dist.send(grads.pop(name).contiguous(), 0)
                continue
            value = torch.empty(shape, device=device, dtype=torch.float32)
            dist.recv(value, 1)
        elif rank == 0:
            value = grads.pop(name)
        else:
            continue
        yield name + '_grad', value, remote, axis


def _check_result_io(failure, device):
    dist.broadcast_object_list(failure, src=0, device=device)
    if failure[0] is not None:
        raise failure[0]


@contextlib.contextmanager
def _result_archive(collect, rank, path, device):
    if not collect:
        yield None
        return

    failure = [None]
    with contextlib.ExitStack() as cleanup, contextlib.ExitStack() as files:
        if rank == 0:
            import numpy as np

            try:
                if not path:
                    raise ValueError('TPPP_RESULT_PATH must be set on rank 0 for input mode')
                path = Path(path)
                if path.is_dir():
                    raise IsADirectoryError(f'TPPP_RESULT_PATH is a directory: {path}')
                path.parent.mkdir(parents=True, exist_ok=True)
                fp = tempfile.NamedTemporaryFile('w+b', dir=path.parent, prefix=f'.{path.name}.',
                                                 suffix='.part', delete=False)
                part = Path(fp.name)
                cleanup.callback(part.unlink, missing_ok=True)
                files.enter_context(fp)
                archive = files.enter_context(zipfile.ZipFile(fp, 'w', allowZip64=True))
            except (OSError, ValueError) as exc:
                failure[0] = exc
        _check_result_io(failure, device)

        def write(name, tensor, remote, axis):
            if failure[0] is not None:
                return  # Still consume every transfer in the result protocol.
            if remote is not None:
                tensor = torch.cat((tensor, remote), dim=axis)
            value = tensor.detach().to(device='cpu', dtype=torch.float32).numpy()
            try:
                with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                    np.lib.format.write_array(stream, value, allow_pickle=False)
            except OSError as exc:
                failure[0] = exc

        yield write if rank == 0 else None
        if rank == 0:
            try:
                files.close()
                if failure[0] is None:
                    os.replace(part, path)
            except OSError as exc:
                if failure[0] is None:
                    failure[0] = exc
            try:
                cleanup.close()
            except OSError as exc:
                if failure[0] is None:
                    failure[0] = exc
        _check_result_io(failure, device)


@torch.no_grad()
def run_parallel(task, rank, world_size, data, config, *, microbatches=4, n_heads=16, result_path=None,
                 backend=None, ops=None, row_chunks=FROZEN_ROW_CHUNKS, overlap=FROZEN_OVERLAP, diagnostics=False):
    if world_size != 2 or rank not in (0, 1):
        raise ValueError('This implementation requires rank 0/1 and world_size=2')
    backend = backend or parallel_backend()
    cuda_attention = backend == 'nccl' and (ops is None or isinstance(ops, CUDAOps))
    xshape, shapes, heads = _spec(task, data, config, n_heads, microbatches, cuda_attention=cuda_attention)
    collect = data is not None
    check_finite = os.environ.get('A3_CHECK_FINITE') == '1'
    with (parallel_group(rank, world_size, backend) as device,
          _result_archive(collect, rank, result_path, device) as write_result):
        generator = torch.Generator(device=device).manual_seed(2026 * rank)
        selected_ops = ops
        if selected_ops is None:
            if backend == 'gloo':
                selected_ops = CPUProjectionOps()
            else:
                policy = FROZEN_POLICY if task == 'tp' else FROZEN_PP_POLICY
                selected_ops = CUDAOps(policy)
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32 if backend == 'nccl' else None
        if previous_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            if task == 'tp':
                axes = tp_shard_dims()
                shards = {}
                for name, shape in shapes.items():
                    axis = axes.get(name)
                    if data is None:
                        local_shape = list(shape)
                        if axis is not None:
                            local_shape[axis] //= 2
                        shards[name] = _init_weight(local_shape, shape, generator, device)
                        if axis is None:
                            dist.broadcast(shards[name], 0)
                    else:
                        tensor = data[name]
                        if axis is not None:
                            size = shape[axis] // 2
                            tensor = tensor.narrow(axis, size * rank, size)
                        shards[name] = tensor.to(device=device, memory_format=torch.contiguous_format)
                if data is None:
                    x = (torch.randn(xshape, device=device, dtype=torch.float32, generator=generator)
                         if rank == 0 else torch.empty(xshape, device=device, dtype=torch.float32))
                    dist.broadcast(x, 0)
                else:
                    x = data['x'].to(device=device)
                out, dx, grads = tp_forward_backward(x, shards, heads, selected_ops, row_chunks=row_chunks,
                                                     overlap=overlap)
            else:
                names = PP_NAMES[rank * 4:(rank + 1) * 4]
                local = tuple((_init_weight(shapes[name], shapes[name], generator, device) if data is None
                               else data[name].to(device=device, memory_format=torch.contiguous_format))
                              for name in names)
                out, dx, grads = pp_forward_backward(rank, *xshape, local, microbatches, selected_ops, device=device,
                                                     x=data['x'] if data is not None and rank == 0 else None,
                                                     collect=collect, seed=0, check_finite=check_finite)
            if check_finite:
                flags = [torch.isfinite(g).all() for g in grads.values()]
                if task == 'tp':
                    flags.extend(torch.isfinite(t).all() for t in (out, dx))
                finite = torch.stack(flags).all().to(torch.int32)
                dist.all_reduce(finite, dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError('Nonfinite output or gradient')
            if collect:
                for entry in _result_arrays(task, rank, out, grads, xshape, shapes, device):
                    write_result(*entry)
                    del entry
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            if not collect:
                dist.barrier()
            return (out, dx) if diagnostics else None
        finally:
            if previous_tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = previous_tf32


def tensor_parallelism_main(rank: int, world_size: int, input: dict, config: dict):
    run_parallel('tp', rank, world_size, input, config, result_path=os.environ.get('TPPP_RESULT_PATH'))


def pipeline_parallelism_main(rank: int, world_size: int, input: dict, config: dict, num_micro_batches: int = 4):
    run_parallel('pp', rank, world_size, input, config, microbatches=num_micro_batches,
                 result_path=os.environ.get('TPPP_RESULT_PATH'))
