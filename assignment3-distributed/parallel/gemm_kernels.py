"""Stride-aware FP32 GEMM interfaces and exact GeLU kernels for SM80."""

from functools import lru_cache as _gemm_cache
from math import gcd as _gemm_gcd


_GEMM_POLICIES = ('ieee', 'tf32x3', 'fp16_acc32', 'fp16_compensated')
_GEMM_PACK_BLOCK = 1024


@_gemm_cache(maxsize=1)
def _gemm_load_triton():
    # Triton 3.1 lowers source against module globals, not closure variables.
    global _gemm_tl, _gemm_libdevice, _gemm_exact, _gemm_ordered_dw_kernel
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

    @triton.jit
    def _gemm_ordered_dw(A, B, Z, M: _gemm_tl.constexpr, N: _gemm_tl.constexpr,
                         K: _gemm_tl.constexpr, WINDOW: _gemm_tl.constexpr,
                         BM: _gemm_tl.constexpr, BN: _gemm_tl.constexpr, BK: _gemm_tl.constexpr):
        pid = _gemm_tl.program_id(0)
        tiles_m = _gemm_tl.cdiv(M, BM)
        tiles_n = _gemm_tl.cdiv(N, BN)
        first_m = (pid // (8 * tiles_n)) * 8
        rows = _gemm_tl.minimum(tiles_m - first_m, 8)
        local = pid % (8 * tiles_n)
        mi = (first_m + local % rows) * BM + _gemm_tl.arange(0, BM)
        ni = (local // rows) * BN + _gemm_tl.arange(0, BN)
        lane_k = _gemm_tl.arange(0, BK)
        zi = mi[:, None].to(_gemm_tl.int64) * N + ni[None, :]
        valid = (mi[:, None] < M) & (ni[None, :] < N)
        running = _gemm_tl.load(Z + zi, valid, other=0)
        for micro in range(WINDOW):
            # Preserve separate zero-initialized IEEE dots and FIFO additions.
            part = _gemm_tl.full((BM, BN), 0, _gemm_tl.float32)
            for tile in range(_gemm_tl.cdiv(K, BK)):
                ki = tile * BK + lane_k
                ai = (micro.to(_gemm_tl.int64) * K + ki[None, :]) * M + mi[:, None]
                bi = (micro.to(_gemm_tl.int64) * K + ki[:, None]) * N + ni[None, :]
                a = _gemm_tl.load(A + ai, (mi[:, None] < M) & (ki[None, :] < K), other=0)
                b = _gemm_tl.load(B + bi, (ki[:, None] < K) & (ni[None, :] < N), other=0)
                part = _gemm_tl.dot(a, b, part, input_precision='ieee')
            running = part + running
        _gemm_tl.store(Z + zi, running, valid)

    _gemm_ordered_dw_kernel = _gemm_ordered_dw

    return _gemm_absmax, _gemm_pack, _gemm_matmul, _gemm_gelu_tile


def _gemm_require_fp32_matrix(x):
    import torch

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
            gcd = _gemm_gcd(s0, s1)
            if s1 // gcd < m and s0 // gcd < n:
                raise ValueError('out must have non-overlapping elements')


def _gemm_pack_operand(x, reduce_kernel, pack_kernel):
    import torch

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
    elif policy == 'fp16_compensated':
        bm, bn, bk = (16 if m <= 16 else 32), 64, 32
    else:
        bm, bn, bk = (16 if m <= 16 else 32 if m < 64 else 64), 64, 32
    k_tiles = (k + bk - 1) // bk
    return bm, bn, bk, 8 if policy == 'fp16_compensated' else max(1, k_tiles)


def _gemm_dispatch(a, b, policy, out, accumulate, epilogue):
    import torch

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
    y = a.new_empty((m, n)) if epilogue == 'pair' else out
    if m and n:
        reduce_kernel, pack_kernel, gemm_kernel, _ = _gemm_load_triton()
        with torch.cuda.device(a.device):
            if policy == 'fp16_compensated' and k:
                a, al, ea = _gemm_pack_operand(a, reduce_kernel, pack_kernel)
                b, bl, eb = _gemm_pack_operand(b, reduce_kernel, pack_kernel)
            else:
                # These arguments are dead in the other specializations.
                al, bl, ea, eb = a, b, a, b
            bm, bn, bk, group_k = _gemm_tiles(policy, m, k)
            wide = (_gemm_wide_index(a.shape, a.stride()) or _gemm_wide_index(b.shape, b.stride())
                    or _gemm_wide_index(out.shape, out.stride()) or _gemm_wide_index(y.shape, y.stride()))
            grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
            gemm_kernel[grid](a, b, al, bl, ea, eb, out, y, m, n, k,
                              *a.stride(), *b.stride(), *out.stride(), policy, accumulate, epilogue,
                              wide, bm, bn, bk, group_k, num_warps=4, num_stages=2)
    return (out, y) if epilogue == 'pair' else out


def cuda_gemm(a, b, policy, *, out=None, accumulate=False, gelu_epilogue=False):
    """Write ``a @ b``, optionally adding existing ``out`` before applying GeLU.

    ``out`` must have non-overlapping elements and must not alias an operand.
    The input operands may be strided views, including transposes and broadcasts.
    """
    return _gemm_dispatch(a, b, policy, out, accumulate, 'gelu' if gelu_epilogue else 'none')


def cuda_gemm_with_preactivation(a, b, policy):
    """Return the raw projection and its GeLU from the same GEMM launch."""
    return _gemm_dispatch(a, b, policy, None, False, 'pair')


def cuda_ordered_dw(dst, pairs):
    """Accumulate a FIFO window of equal-sized microbatches into one FP32 dW."""
    import torch

    m, k = pairs[0][0].shape
    n = pairs[0][1].shape[1]
    if m == 0 or n == 0 or k == 0:
        return
    _gemm_check_output(dst, (m, n), pairs[0][0].device)
    if not dst.is_contiguous():
        raise ValueError('ordered dW requires a contiguous destination')
    _gemm_load_triton()
    # Pack only the deferred activations/derivatives, never a full dW buffer.
    with torch.cuda.device(dst.device):
        a = torch.stack([dz_t.T for dz_t, _ in pairs], dim=0).contiguous()
        b = torch.stack([x for _, x in pairs], dim=0).contiguous()
        bm, bn, bk, _ = _gemm_tiles('ieee', m, k)
        grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
        _gemm_ordered_dw_kernel[grid](a, b, dst, m, n, k, len(pairs), bm, bn, bk,
                                     num_warps=4, num_stages=2)


def ordered_dw_sm80_specs():
    _gemm_load_triton()
    for m, n, k, window in ((16384, 16384, 64, 4), (16384, 16384, 64, 16), (13, 17, 19, 3)):
        bm, bn, bk, _ = _gemm_tiles('ieee', m, k)
        yield _gemm_ordered_dw_kernel, dict.fromkeys(range(3), '*fp32'), dict(
            M=m, N=n, K=k, WINDOW=window, BM=bm, BN=bn, BK=bk), dict(num_warps=4, num_stages=2)


def _gemm_gelu_dispatch(z, dy, transpose):
    import torch

    _gemm_require_fp32_matrix(z)
    backward = dy is not None
    if backward:
        _gemm_require_fp32_matrix(dy)
        if z.shape != dy.shape or z.device != dy.device:
            raise ValueError('GeLU derivative operands must have matching shape and device')
    else:
        dy = z
    m, n = z.shape
    out = z.new_empty((n, m) if transpose else (m, n))
    if m and n:
        _, _, _, kernel = _gemm_load_triton()
        bm, bn = 16, 32
        wide = (_gemm_wide_index(z.shape, z.stride()) or _gemm_wide_index(dy.shape, dy.stride())
                or _gemm_wide_index(out.shape, out.stride()))
        grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
        with torch.cuda.device(z.device):
            kernel[grid](z, dy, out, m, n, *z.stride(), *dy.stride(), backward, transpose, wide, bm, bn)
    return out


def cuda_gelu(z):
    return _gemm_gelu_dispatch(z, None, False)


def cuda_gelu_backward(z, dy):
    return _gemm_gelu_dispatch(z, dy, False)


def cuda_dgelu_transposed(z, dy):
    """Write GeLU's input derivative directly in contiguous transposed layout."""
    return _gemm_gelu_dispatch(z, dy, True)


def gemm_sm80_specs():
    """Yield Triton 3.1 ASTSource inputs without launching kernels or touching CUDA."""
    reduce_kernel, pack_kernel, gemm_kernel, gelu_kernel = _gemm_load_triton()
    odd_strides = dict(COLS=37, COUNT=17 * 37, S0=1, S1=19, WIDE=False, BLOCK=_GEMM_PACK_BLOCK)
    yield reduce_kernel, {0: '*fp32', 1: '*i32'}, dict(odd_strides, FINAL=True), {}
    yield reduce_kernel, {0: '*fp32', 1: '*i32'}, dict(odd_strides, COUNT=97 * 37, FINAL=False), {}
    yield reduce_kernel, {0: '*i32', 1: '*i32'}, dict(COLS=1, COUNT=13, S0=1, S1=0,
                                                     WIDE=False, BLOCK=_GEMM_PACK_BLOCK, FINAL=True), {}
    yield pack_kernel, {0: '*fp32', 1: '*i32', 2: '*fp16', 3: '*fp16'}, odd_strides, {}

    for policy in _GEMM_POLICIES:
        for m, n, k, a, b, z, add, epilogue in (
            (21, 33, 557, (1, 23), (70, 2), (1, 25), False, 'none'),
            (16384, 16384, 64, (1, 16384), (16384, 1), (16384, 1), True, 'none'),
            (8, 35, 37, (37, 1), (1, 39), (35, 1), False, 'gelu'),
            (64, 16384, 16384, (16384, 1), (1, 16384), (16384, 1), False, 'pair'),
        ):
            compensated = policy == 'fp16_compensated'
            dtype = '*fp16' if compensated else '*fp32'
            exp_dtype = '*i32' if compensated else '*fp32'
            signature = dict(enumerate((dtype, dtype, dtype, dtype, exp_dtype, exp_dtype, '*fp32', '*fp32')))
            bm, bn, bk, group_k = _gemm_tiles(policy, m, k)
            # Packed matrices retain the original stride ordering with dense planes.
            if compensated and k:
                a = (1, m) if a[0] < a[1] else (k, 1)
                b = (1, k) if b[0] < b[1] else (n, 1)
            constants = dict(M=m, N=n, K=k, A0=a[0], A1=a[1], B0=b[0], B1=b[1], Z0=z[0], Z1=z[1],
                             POLICY=policy, ADD=add, EPILOGUE=epilogue, WIDE=False,
                             BM=bm, BN=bn, BK=bk, GROUP_K=group_k)
            yield gemm_kernel, signature, constants, dict(num_warps=4, num_stages=2)

    for backward, transpose in ((False, False), (True, False), (True, True)):
        yield gelu_kernel, dict.fromkeys(range(3), '*fp32'), dict(
            M=19, N=37, Z0=40, Z1=1, D0=1, D1=23, BACKWARD=backward, TRANSPOSE=transpose,
            WIDE=False, BM=16, BN=32,
        ), {}
