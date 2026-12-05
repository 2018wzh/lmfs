"""Training-only INT8 contraction with a separate scale per row and 64 K elements.

In a forward projection no activation scale spans two tokens. Each K group contributes
one INT8 x INT8 -> INT32 dot, rescaled and accumulated in FP32. Backward encodes the
operands in their new orientations instead of transposing incompatible forward scales.
"""

from functools import lru_cache

import torch

from ..parallel.int8_gemm import int8_dot


_TRAIN_INT8_GROUP = 64


def _train_int8_cpu_pack(x):
    x = x.float()
    peak = x.abs().amax(dim=1, keepdim=True)
    q = (x / torch.where(peak == 0, 1., peak) * 127.).round().clamp_(-127, 127).to(torch.int8)
    mantissa, exponent = torch.frexp(peak)
    return q, mantissa, exponent


@lru_cache(maxsize=1)
def _train_int8_jit():
    global _ti8, _ti8_libdevice
    import triton
    import triton.language as _ti8
    from triton.language.extra.cuda import libdevice as _ti8_libdevice

    @triton.jit
    def train_int8_pack(X, Q, MANT, EXP, M: _ti8.constexpr, K: _ti8.constexpr, S0: _ti8.constexpr,
                        S1: _ti8.constexpr, G: _ti8.constexpr):
        row = _ti8.program_id(0) * 16 + _ti8.arange(0, 16)
        group = _ti8.program_id(1)
        ng = _ti8.cdiv(K, G)
        col = group * G + _ti8.arange(0, G)
        x = _ti8.load(X + row[:, None] * S0 + col[None, :] * S1,
                      (row[:, None] < M) & (col[None, :] < K), other=0).to(_ti8.float32)
        peak = _ti8.max(_ti8.abs(x), axis=1)
        # Normalize subnormal inputs before extracting the FP32 exponent or dividing.
        denormal = (peak.to(_ti8.int32, bitcast=True) & 0x7f800000) == 0
        normalized = _ti8.where(denormal, peak * 16777216., peak)
        x = _ti8.where(denormal[:, None], x * 16777216., x)
        q = _ti8_libdevice.rint(_ti8.div_rn(x, _ti8.where(peak == 0., 1., normalized)[:, None]) * 127.)
        bits = normalized.to(_ti8.int32, bitcast=True)
        mantissa = ((bits & 0x007fffff) | 0x3f000000).to(_ti8.float32, bitcast=True)
        exponent = (bits >> 23) - 126 - _ti8.where(denormal, 24, 0)
        q = _ti8.maximum(-127., _ti8.minimum(127., q)).to(_ti8.int8)
        # Write zero-padded final K group to keep the tensor-core loads regular.
        _ti8.store(Q + row[:, None] * (ng * G) + col[None, :], q, row[:, None] < M)
        _ti8.store(MANT + row * ng + group, _ti8.where(peak == 0., 0., mantissa), row < M)
        _ti8.store(EXP + row * ng + group, _ti8.where(peak == 0., 0, exponent), row < M)

    @triton.jit
    def train_int8_dot(A, MA, EA, B, MB, EB, OUT, M: _ti8.constexpr, N: _ti8.constexpr,
                       NG: _ti8.constexpr, G: _ti8.constexpr):
        row = _ti8.program_id(0) * 32 + _ti8.arange(0, 32)
        col = _ti8.program_id(1) * 64 + _ti8.arange(0, 64)
        k = _ti8.arange(0, G)
        acc = _ti8.full((32, 64), 0., _ti8.float32)
        for group in range(NG):
            a = _ti8.load(A + row[:, None] * (NG * G) + group * G + k[None, :], row[:, None] < M, other=0)
            b = _ti8.load(B + col[:, None] * (NG * G) + group * G + k[None, :], col[:, None] < N, other=0)
            ma = _ti8.load(MA + row * NG + group, row < M, other=0)
            mb = _ti8.load(MB + col * NG + group, col < N, other=0)
            ea = _ti8.load(EA + row * NG + group, row < M, other=0)
            eb = _ti8.load(EB + col * NG + group, col < N, other=0)
            dot = _ti8.dot(a, _ti8.trans(b), out_dtype=_ti8.int32)
            s = (ma[:, None] * mb[None, :]) * (1. / (127. * 127.))
            acc += _ti8_libdevice.ldexp(dot.to(_ti8.float32) * s, ea[:, None] + eb[None, :])
        _ti8.store(OUT + row[:, None] * N + col[None, :], acc, (row[:, None] < M) & (col[None, :] < N))

    return train_int8_pack, train_int8_dot


def _train_int8_cuda_pack(x, groups, kernel):
    rows, k = x.shape
    g = _TRAIN_INT8_GROUP
    q = torch.empty((rows, groups * g), device=x.device, dtype=torch.int8)
    mantissa = torch.empty((rows, groups), device=x.device, dtype=torch.float32)
    exponent = torch.empty((rows, groups), device=x.device, dtype=torch.int32)
    kernel[((rows + 15) // 16, groups)](x, q, mantissa, exponent, rows, k, *x.stride(), g)
    return q, mantissa, exponent


def grouped_int8_mm(a, b_rows, *, out_dtype):
    """Compute a[M,K] @ b_rows[N,K]. CPU is the integer arithmetic reference."""
    m, k = a.shape
    n, kb = b_rows.shape
    if kb != k or a.device != b_rows.device:
        raise ValueError('Block INT8 operands must share their K dimension and device')
    g = _TRAIN_INT8_GROUP
    if a.is_cuda:
        pack, dot = _train_int8_jit()
        ng = (k + g - 1) // g
        with torch.cuda.device(a.device):
            qa, ma, ea = _train_int8_cuda_pack(a, ng, pack)
            qb, mb, eb = _train_int8_cuda_pack(b_rows, ng, pack)
            out = torch.empty((m, n), dtype=out_dtype, device=a.device)
            dot[((m + 31) // 32, (n + 63) // 64)](qa, ma, ea, qb, mb, eb, out, m, n, ng, g)
        return out
    out = torch.zeros((m, n), dtype=torch.float32, device=a.device)
    for start in range(0, k, g):
        qa, ma, ea = _train_int8_cpu_pack(a[:, start:start + g])
        qb, mb, eb = _train_int8_cpu_pack(b_rows[:, start:start + g])
        s = (ma * mb.T).mul_(1. / (127. * 127.))
        term = int8_dot(qa, qb.T).float().mul_(s)
        # The wide scaling operation covers the full combined exponent range
        # even where a standalone FP32 power of two would be zero or infinite.
        out.add_(torch.ldexp(term.double(), ea + eb.T).float())
    return out.to(out_dtype)


def grouped_int8_sm80_specs():
    pack, dot = _train_int8_jit()
    for dtype, strides in (('*bf16', (1600, 1)), ('*fp32', (1, 1600))):
        yield pack, dict(X=dtype, Q='*i8', MANT='*fp32', EXP='*i32'), dict(
            M=1600, K=1600, S0=strides[0], S1=strides[1], G=64), {}
    for dtype in ('*bf16', '*fp32'):
        yield dot, dict(A='*i8', MA='*fp32', EA='*i32', B='*i8', MB='*fp32', EB='*i32', OUT=dtype), dict(
            M=35, N=71, NG=3, G=64), {}
