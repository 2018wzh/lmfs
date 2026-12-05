"""Signed INT8 dot products and independently scaled row/column residual slices."""

from functools import lru_cache as _int8_cache

from .gemm_kernels import _gemm_wide_index


# (-128) * (-128) is the largest signed INT8 product. This bounds every
# partial sum too, independently of the order used by the tensor cores.
INT8_DOT_SAFE_K = ((1 << 31) - 1) // (128 * 128)


@_int8_cache(maxsize=1)
def _int8_load_triton():
    global _int8_tl, _int8_libdevice
    import triton
    import triton.language as _int8_tl
    from triton.language.extra.cuda import libdevice as _int8_libdevice

    @triton.jit
    def _int8_mm(A, B, C, AS, BS, AE, BE, M: _int8_tl.constexpr, N: _int8_tl.constexpr, K: _int8_tl.constexpr,
                 A0: _int8_tl.constexpr, A1: _int8_tl.constexpr, B0: _int8_tl.constexpr, B1: _int8_tl.constexpr,
                 SCALED: _int8_tl.constexpr, ADD: _int8_tl.constexpr, WIDE: _int8_tl.constexpr,
                 BM: _int8_tl.constexpr, BN: _int8_tl.constexpr, BK: _int8_tl.constexpr):
        pid = _int8_tl.program_id(0)
        row = pid // _int8_tl.cdiv(N, BN)
        col = pid % _int8_tl.cdiv(N, BN)
        lane = _int8_tl.arange(0, BK)
        if WIDE:
            row = row.to(_int8_tl.int64)
            col = col.to(_int8_tl.int64)
            lane = lane.to(_int8_tl.int64)
        i = row * BM + _int8_tl.arange(0, BM)
        j = col * BN + _int8_tl.arange(0, BN)
        dot = _int8_tl.full((BM, BN), 0, _int8_tl.int32)
        for tile in range(_int8_tl.cdiv(K, BK)):
            k = tile * BK + lane
            av = _int8_tl.load(A + i[:, None] * A0 + k[None, :] * A1,
                               (i[:, None] < M) & (k[None, :] < K), other=0)
            bv = _int8_tl.load(B + k[:, None] * B0 + j[None, :] * B1,
                               (k[:, None] < K) & (j[None, :] < N), other=0)
            dot = _int8_tl.dot(av, bv, dot, out_dtype=_int8_tl.int32)
        dst = C + i[:, None] * N + j[None, :]
        mask = (i[:, None] < M) & (j[None, :] < N)
        if SCALED:
            sa = _int8_tl.load(AS + i, i < M, other=0)
            sb = _int8_tl.load(BS + j, j < N, other=0)
            ea = _int8_tl.load(AE + i, i < M, other=0)
            eb = _int8_tl.load(BE + j, j < N, other=0)
            mantissa = dot.to(_int8_tl.float64) * sa[:, None] * sb[None, :]
            value = _int8_libdevice.ldexp(mantissa, ea[:, None] + eb[None, :])
            if ADD:
                value += _int8_tl.load(dst, mask, other=0)
            _int8_tl.store(dst, value, mask)
        else:
            _int8_tl.store(dst, dot, mask)

    return _int8_mm


def _int8_check_matrix(x):
    import torch

    if x.ndim != 2 or x.device.type not in ('cpu', 'cuda') or x.layout != torch.strided:
        raise ValueError('expected a strided CPU or CUDA matrix')
    if x.is_cuda and torch.cuda.get_device_capability(x.device)[0] < 8:
        raise ValueError('the INT8 CUDA backend requires SM80 or newer')


def _int8_check_pair(a, b):
    if a.device != b.device or a.shape[1] != b.shape[0]:
        raise ValueError('INT8 GEMM operands must have matching inner dimensions and device')


def _int8_launch(a, b, out, scales=None, add=False):
    import torch

    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk = 32, 64, 64
    wide = any(_gemm_wide_index(x.shape, x.stride()) for x in (a, b, out))
    grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn),)
    sa, sb, ea, eb = (a, b, a, b) if scales is None else scales
    with torch.cuda.device(a.device):
        _int8_load_triton()[grid](a, b, out, sa, sb, ea, eb, m, n, k, *a.stride(), *b.stride(),
                                   scales is not None, add, wide, bm, bn, bk, num_warps=4, num_stages=2)


def int8_dot(a, b):
    """Exact INT32 ``a @ b`` for signed INT8 matrices with K <= INT8_DOT_SAFE_K."""
    import torch

    _int8_check_matrix(a)
    _int8_check_matrix(b)
    _int8_check_pair(a, b)
    if a.dtype != torch.int8 or b.dtype != torch.int8:
        raise ValueError('int8_dot requires signed INT8 matrices')
    if a.shape[1] > INT8_DOT_SAFE_K:
        raise ValueError(f'K exceeds the safe INT32 accumulation limit ({INT8_DOT_SAFE_K})')
    shape = (a.shape[0], b.shape[1])
    if not all((*shape, a.shape[1])):
        return a.new_zeros(shape, dtype=torch.int32)
    if not a.is_cuda:
        return a.int() @ b.int()
    out = a.new_empty(shape, dtype=torch.int32)
    _int8_launch(a, b, out)
    return out


def _int8_plane(x, axis):
    import torch

    if not x.numel():
        shape = (x.shape[0], 1) if axis == 1 else (1, x.shape[1])
        peak = x.new_zeros(shape)
    else:
        minimum, maximum = torch.aminmax(x, dim=axis, keepdim=True)
        peak = torch.maximum(minimum.neg_(), maximum)
    # The quantization ratio is bounded by one without ever forming the
    # reciprocal of a possibly subnormal peak.
    divisor = torch.where(peak == 0, 1., peak)
    quant = (x / divisor).mul_(127.).round_().to(torch.int8)
    return quant, peak


def _int8_scaled_plane(quant, peak, lift=None):
    import torch

    mantissa, exponent = torch.frexp(peak.double())
    if lift is not None:
        exponent.sub_(lift)
    return quant, mantissa.div_(127.), exponent


def _int8_encode(x, axis, low):
    import torch

    _int8_check_matrix(x)
    if not x.is_floating_point():
        raise ValueError('INT8 slicing requires floating-point matrices')
    x = x.detach()
    if x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    hi, peak = _int8_plane(x, axis)
    high = _int8_scaled_plane(hi, peak)
    planes = (high,)
    if low:
        # Keep a tiny neighbor of a large, exactly encoded peak in the
        # original units. For uniformly tiny FP64 groups, lift instead so
        # a residual smaller than the least subnormal still has a scale.
        lift = None
        if x.dtype == torch.float64:
            lift = (high[2] < -959).int().mul_(120)
            x, peak = torch.ldexp(x, lift), torch.ldexp(peak, lift)
        residual = torch.addcmul(x, hi.to(x.dtype).div_(127.), peak, value=-1.)
        lo, low_peak = _int8_plane(residual, axis)
        planes += (_int8_scaled_plane(lo, low_peak, lift),)
    return planes


def int8_encode_rhs(b, terms):
    """Encode columns of finite floating-point RHS ``b[K,N]`` for reuse with this orientation."""
    if type(terms) is not int or not 1 <= terms <= 4:
        raise ValueError('terms must be an integer from 1 through 4')
    return terms, _int8_encode(b, 0, terms >= 2)


def _int8_cpu_rescale(dot, sa, sb, ea, eb):
    mantissa = dot.double().mul_(sa).mul_(sb)
    exponent = ea + eb
    # PyTorch ldexp can materialize the power of two before multiplying.
    # Split the combined exponent into finite factors, so even a zero dot
    # with two enormous peaks stays zero. A nonzero mantissa here is at
    # least 1 / (4 * 127**2); any excess still outside the second range
    # already saturates the FP64 result.
    first = exponent.clamp(-1022, 1023)
    return mantissa.ldexp_(first).ldexp_(exponent.sub_(first).clamp_(-1022, 1023))


def int8_apply_rhs(a, encoded):
    """Return FP32 ``a @ b`` using an RHS from int8_encode_rhs; no autograd tape."""
    import torch

    terms, rhs = encoded
    lhs = _int8_encode(a, 1, terms >= 3)
    _int8_check_pair(a, rhs[0][0])
    m, k = a.shape
    n = rhs[0][0].shape[1]
    if not (m and n and k):
        return a.new_zeros((m, n), dtype=torch.float32)
    # Each dot fits INT32; accumulate scaled chunks and compensation terms in
    # FP64 before the final FP32 rounding, including cancellations across chunks.
    add = False
    out = None
    if a.is_cuda:
        dtype = torch.float32 if terms == 1 and k <= INT8_DOT_SAFE_K else torch.float64
        out = a.new_empty((m, n), dtype=dtype)
    for term in range(terms):  # HH, HL, LH, LL
        left, sa, ea = lhs[term // 2]
        right, sb, eb = rhs[term % 2]
        for start in range(0, k, INT8_DOT_SAFE_K):
            aa = left[:, start:start + INT8_DOT_SAFE_K]
            bb = right[start:start + INT8_DOT_SAFE_K, :]
            if a.is_cuda:
                _int8_launch(aa, bb, out, (sa, sb, ea, eb), add)
            else:
                part = _int8_cpu_rescale(aa.int() @ bb.int(), sa, sb, ea, eb)
                if add:
                    out.add_(part)
                else:
                    out = part
            add = True
    return out.float()


def int8_slicing(a, b, terms):
    """Return FP32 GEMM using the first ``terms`` of HH, HL, LH, LL, in that order."""
    return int8_apply_rhs(a, int8_encode_rhs(b, terms))


def int8_sm80_specs():
    """Triton 3.1 offline compile inputs for signed MMA, tails and scaled accumulation."""
    kernel = _int8_load_triton()
    for scaled, add, wide, out in ((False, False, False, '*i32'), (True, False, False, '*fp32'),
                                   (True, False, False, '*fp64'), (True, True, True, '*fp64')):
        scale = '*fp64' if scaled else '*i8'
        exponent = '*i32' if scaled else '*i8'
        yield kernel, dict(enumerate(('*i8', '*i8', out, scale, scale, exponent, exponent))), dict(
            M=37, N=67, K=137, A0=1, A1=41, B0=137, B1=2, SCALED=scaled,
            ADD=add, WIDE=wide, BM=32, BN=64, BK=64,
        ), dict(num_warps=4, num_stages=2)
