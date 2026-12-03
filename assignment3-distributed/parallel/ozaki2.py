from functools import lru_cache

import torch

from .int8_gemm import INT8_DOT_SAFE_K, int8_dot


_OZAKI_BITS = (7, 9, 10, 12, 13, 16)
# Pairwise coprime, with centered representatives in [-127, 127].
_OZAKI_MODULI = (255, 253, 251, 247, 239, 241, 233)
_OZAKI_INT64_MAX = (1 << 63) - 1


@lru_cache(maxsize=256)
def _ozaki_plan(k, bits):
    """Host-only Garner steps (modulus, prefix product, prefix inverse)."""
    twice_bound = 2 * k * ((1 << bits) - 1) ** 2
    steps, prefix = [], 1
    for modulus in _OZAKI_MODULI:
        steps.append((modulus, prefix, pow(prefix, -1, modulus)))
        prefix *= modulus
        if prefix > _OZAKI_INT64_MAX:
            break
        if prefix > twice_bound:
            return tuple(steps)
    raise OverflowError('Ozaki CRT cannot cover this signed dot product in int64')


def _ozaki_crt(residues, plan):
    """Fold signed int32 dot products into the centered representative, exactly."""
    residues = iter(residues)
    x = next(residues).remainder(plan[0][0]).long()
    for modulus, prefix, inverse in plan[1:]:
        # x < prefix. Reduce x before subtracting so even the inverse multiply
        # is bounded by (2**31 + modulus) * modulus, independent of prefix.
        digit = x.remainder(modulus).neg_().add_(next(residues)).mul_(inverse).remainder_(modulus)
        x.add_(digit, alpha=prefix)  # stays < prefix * modulus <= INT64_MAX
    modulus, prefix, _ = plan[-1]
    capacity = prefix * modulus
    return torch.where(x > capacity // 2, x - capacity, x)


def _ozaki_quantize(x, axis, limit):
    if x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    peak = x.abs().amax(dim=axis, keepdim=True)
    # Divide before multiplying: a finite FP32 peak can be near FLT_MAX.
    q = (x / torch.where(peak == 0, 1., peak)).mul_(limit).round_().int()
    return q, peak


def _ozaki_centered(q, modulus):
    half = modulus // 2
    return (q + half).remainder_(modulus).sub_(half).to(torch.int8)


def _ozaki_dots(qa, qb, plan):
    for modulus, _, _ in plan:
        yield int8_dot(_ozaki_centered(qa, modulus), _ozaki_centered(qb, modulus))


def ozaki2_gemm(a, b, bits):
    """Approximate A @ B with row/column quantization and exact integer GEMMs.

    bits counts magnitude bits, excluding sign. The same scales apply across K,
    including when int32 accumulator safety requires more than one K chunk.
    """
    if bits not in _OZAKI_BITS or not isinstance(bits, int):
        raise ValueError(f'Ozaki magnitude bits must be one of {_OZAKI_BITS}')
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError('Ozaki GEMM expects matrices (M,K) and (K,N)')
    if a.device != b.device or not (a.is_floating_point() and b.is_floating_point()):
        raise ValueError('Ozaki GEMM expects floating matrices on the same device')
    m, k = a.shape
    n = b.shape[1]
    if not (m and k and n):
        return a.new_zeros((m, n), dtype=torch.float32)
    limit = (1 << bits) - 1
    if k * limit ** 2 > _OZAKI_INT64_MAX:
        raise OverflowError('Ozaki signed dot product can exceed int64')

    qa, peak_a = _ozaki_quantize(a, 1, limit)
    qb, peak_b = _ozaki_quantize(b, 0, limit)
    total = None
    for start in range(0, k, INT8_DOT_SAFE_K):
        stop = min(k, start + INT8_DOT_SAFE_K)
        plan = _ozaki_plan(stop - start, bits)
        part = _ozaki_crt(_ozaki_dots(qa[:, start:stop], qb[start:stop], plan), plan)
        if total is None:
            total = part
        else:
            total.add_(part)
    # Rescale in FP64 so intermediate range/rounding doesn't spoil an FP32
    # result (e.g. a tiny row paired with a large column).
    if a.dtype == torch.float64 or b.dtype == torch.float64:
        ma, ea = torch.frexp(peak_a.double())
        mb, eb = torch.frexp(peak_b.double())
        out = total.double().div_(limit ** 2).mul_(ma).mul_(mb)
        # A nonzero integer dot gives |out| >= 0.25 / limit**2. Exponents
        # outside this interval already underflow/overflow the final FP32.
        return torch.ldexp(out, (ea + eb).clamp_(-512, 512)).float()
    return total.double().mul_(peak_a.double() / limit).mul_(peak_b.double() / limit).float()
