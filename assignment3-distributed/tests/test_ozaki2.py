import os
from math import gcd, prod

import pytest
import torch

from a3.parallel.ozaki2 import _ozaki_crt, _ozaki_plan, ozaki2_gemm


@pytest.mark.parametrize(('bits', 'dots'), [(7, 4), (9, 4), (10, 5), (12, 5), (13, 5), (16, 6)])
def test_signed_modulus_budget_at_k4096(bits, dots):
    plan = _ozaki_plan(4096, bits)
    moduli = [m for m, _, _ in plan]
    bound = 2 * 4096 * ((1 << bits) - 1) ** 2
    assert len(plan) == dots
    assert prod(moduli[:-1]) <= bound < prod(moduli) <= (1 << 63) - 1
    for m, prefix, inverse in plan:
        assert gcd(m, prefix) == 1 and m // 2 <= 127
        assert prefix * inverse % m == 1


def test_crt_recovers_centered_endpoints_and_values_beyond_float64_precision():
    plan = _ozaki_plan(131071, 16)
    half = prod(m for m, _, _ in plan) // 2
    assert half > 2 ** 53 + 1
    values = [0, 1, half - 1, half, 2 ** 53, 2 ** 53 + 1, 2 ** 53 + 2]
    values += [prefix // 2 + offset for _, prefix, _ in plan for offset in (-1, 0, 1)]
    x = torch.tensor(values + [-v for v in values], dtype=torch.int64)
    # Feed actual *signed* dot-like representatives near opposite INT32 limits.
    # Multiplying unreduced residues by the inverse in int32 would overflow.
    residues = ((x.remainder(m) + sign * ((2 ** 31 // m - 1) * m)).int()
                for (m, _, _), sign in zip(plan, [1, -1] * len(plan)))
    torch.testing.assert_close(_ozaki_crt(residues, plan), x, atol=0, rtol=0)


@pytest.mark.parametrize('bits', [7, 9, 10, 12, 13, 16])
def test_float_gemm_respects_quantization_error_bound(bits):
    gen = torch.Generator().manual_seed(91)
    a = torch.randn(39, 7, generator=gen).T
    b = torch.randn(11, 39, generator=gen).T
    got = ozaki2_gemm(a, b, bits)
    aa, bb = a.double(), b.double()
    ref = aa @ bb
    # A and B round to their nearest shared grid point. Bound the two
    # first-order errors and their cross term element by element.
    limit = (1 << bits) - 1
    ha = aa.abs().amax(1, keepdim=True) / (2 * limit)
    hb = bb.abs().amax(0, keepdim=True) / (2 * limit)
    bound = ha * bb.abs().sum(0) + aa.abs().sum(1, keepdim=True) * hb + aa.size(1) * ha * hb
    assert got.dtype == torch.float32 and got.shape == ref.shape
    assert torch.all((got.double() - ref).abs() <= bound + ref.abs() * 1e-7)


def test_shared_scales_isolate_outliers_and_zero_axes():
    a = torch.tensor([[1e30, 1., 0.], [0., 3e-30, -1e-30], [0., 0., 0.]])
    b = torch.tensor([[1e-30, 0., 0.], [0., 1e30, 0.], [0., 1e30, 0.]])
    # The 1. in row zero is lost beside 1e30; the other row has its own
    # scale, as does column zero. 65535 is divisible by three.
    got = ozaki2_gemm(a, b, 16)
    torch.testing.assert_close(got, torch.tensor([[1., 0., 0.], [0., 2., 0.], [0., 0., 0.]]))


def test_long_k_exact_cancellation_across_int32_chunks():
    k, q = 131072, 65535
    a = torch.full((1, k), float(q))
    b = torch.full((k, 1), float(q))
    b[k // 2:].neg_()
    a[0, 0] = b[0, 0] = q - 1
    b[-1, 0] = -(q - 2)
    # All other terms cancel: (q - 1)**2 - q*(q - 2) = 1. Converting
    # chunk sums to float32 before combining them would erase this unit.
    torch.testing.assert_close(ozaki2_gemm(a, b, 16), torch.ones(1, 1), atol=0, rtol=0)


def test_float64_extreme_scales_with_finite_fp32_result():
    a = torch.tensor([[1e308, 1e308], [0., 0.]], dtype=torch.float64)
    b = torch.tensor([[1e-308, 1e308], [1e-308, -1e308]], dtype=torch.float64)
    torch.testing.assert_close(ozaki2_gemm(a, b, 13), torch.tensor([[2., 0.], [0., 0.]]))


def test_rejects_unsafe_int64_sum_before_allocating_expanded_operands():
    k = ((1 << 63) - 1) // (65535 ** 2) + 1
    x = torch.tensor(1.)
    with pytest.raises(OverflowError, match='int64'):
        ozaki2_gemm(x.expand(1, k), x.expand(k, 1), 16)


def test_empty_inner_axis_returns_float32_zeros():
    got = ozaki2_gemm(torch.empty(3, 0, dtype=torch.float16), torch.empty(0, 4), 7)
    torch.testing.assert_close(got, torch.zeros(3, 4), atol=0, rtol=0)


@pytest.mark.skipif(os.environ.get('A3_GPU_TESTS') != '1', reason='requires an allocated SM80 device')
def test_sm80_integer_grid_matches_cpu_exact_dot():
    gen = torch.Generator().manual_seed(431)
    q = 65535
    a = torch.randint(-q, q + 1, (257, 11), generator=gen).T
    b = torch.randint(-q, q + 1, (17, 257), generator=gen).T
    # Fix every row/column scale to one while exercising arbitrary signs,
    # wide dot results, and a partial K tile on the real integer backend.
    a[:, 0] = q
    b[0, :] = -q
    ref = (a @ b).float()
    got = ozaki2_gemm(a.to('cuda', torch.float32), b.to('cuda', torch.float32), 16)
    torch.testing.assert_close(got.cpu(), ref, atol=0, rtol=0)
