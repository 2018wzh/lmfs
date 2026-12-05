import os

import pytest
import torch

from a3.parallel.int8_gemm import int8_apply_rhs, int8_dot, int8_encode_rhs, int8_slicing


def _strided_pair(dtype):
    rng = torch.Generator().manual_seed(937)

    def sample(shape):
        if dtype == torch.int8:
            return torch.randint(-128, 128, shape, dtype=dtype, generator=rng)
        high, low = (torch.randint(-125, 126, shape, generator=rng) for _ in range(2))
        return (high * 256 + low).to(dtype) / 1024

    # Storage offsets, transpose, non-unit strides, and partial tiles on all axes.
    a = sample((143, 80))[1::2, 2:76:2].T
    b = sample((71, 140))[:, 1:136:2]
    if dtype != torch.int8:
        # Exact dyadic scales avoid letting an FP32/FP64 rounding tie decide
        # a bin. Distinct K positions keep the sentinels from dominating AB.
        a[:, 0], a[:, 1] = 127 / 4, 127 / 1024
        b[2, :], b[3, :] = 127 / 4, 127 / 1024
    return a, b


def _slice_reference(a, b, terms):
    # Quantize each vector separately in double, then multiply dequantized
    # planes. This checks both scale axes and the choice of cross terms.
    def split(rows):
        high, low = [], []
        for row in rows.double().unbind():
            def quant(x):
                scale = x.abs().max().item() / 127
                return (x / scale).round() * scale if scale else torch.zeros_like(x)
            h = quant(row)
            high.append(h)
            low.append(quant(row - h))
        return torch.stack(high), torch.stack(low)

    ah, al = split(a)
    bh, bl = split(b.T)
    products = ((ah, bh), (ah, bl), (al, bh), (al, bl))
    return sum(x @ y.T for x, y in products[:terms]).float()


def test_signed_dot_matches_int64_on_strides_tails_and_broadcasts():
    a, b = _strided_pair(torch.int8)
    for left, right in ((a, b), (a[:1].expand_as(a), b), (a, b[:1].expand_as(b))):
        torch.testing.assert_close(int8_dot(left, right), (left.long() @ right.long()).int(), rtol=0, atol=0)


def test_dot_safe_boundary_includes_negative_128_squared():
    k = (2**31 - 1) // 128**2
    a = torch.tensor([[-128]], dtype=torch.int8).expand(1, k + 1)
    assert int8_dot(a[:, :k], a[:, :k].T).item() == k * 128**2
    with pytest.raises(ValueError, match='INT32'):
        int8_dot(a, a.T)


@pytest.mark.parametrize('terms', (1, 2, 3, 4))
def test_slices_match_independent_dequantized_products(terms):
    a, b = _strided_pair(torch.float32)
    a[0] = 0
    b[:, 1] = 0
    # Contrast quantization scales of adjacent rows and columns.
    a[1] *= 32
    b[:, 0] *= 16
    torch.testing.assert_close(int8_slicing(a, b, terms), _slice_reference(a, b, terms), atol=4e-5, rtol=2e-5)


def test_low_slices_recover_outliers_and_resolve_near_cancellation():
    # The main dot cancels completely; only the *left* residual contributes.
    a = torch.tensor([[1., 1. + 2**-13]])
    b = torch.tensor([[-1.], [1.]])
    assert int8_slicing(a, b, 2).item() == 0
    torch.testing.assert_close(int8_slicing(a, b, 3), (a.double() @ b.double()).float(), atol=2e-8, rtol=0)
    # Each high plane represents the outlier exactly. Only LL can recover this
    # result: the outliers in the two operands are at disjoint K indices.
    a = torch.tensor([[1e30, 0., 3e-10]])
    b = torch.tensor([[0.], [1e25], [-2e-9]])
    assert int8_slicing(a, b, 3).item() == 0
    torch.testing.assert_close(int8_slicing(a, b, 4), (a.double() @ b.double()).float(), atol=0, rtol=2e-7)


def test_weight_reuse_keeps_original_orientation_and_independent_scales():
    w = torch.tensor([[1., .001, 7., -3.], [0., 100., -2., .5]])
    for b in (w, w.T):
        encoded = int8_encode_rhs(b, 2)
        for sign in (-1, 1):
            a = sign * torch.arange(3 * b.shape[0], dtype=w.dtype).reshape(3, -1)
            torch.testing.assert_close(int8_apply_rhs(a, encoded), _slice_reference(a, b, 2), atol=1e-4, rtol=2e-6)


def test_long_sliced_reduction_preserves_last_unit_after_cancellation():
    # Unchunked, 127^2 times the half-length exceeds INT32_MAX, even though
    # the full result equals one. The reduction boundary is not a sign boundary.
    half = (2**31 - 1) // 127**2 + 1
    b = torch.ones(2 * half + 1, 1)
    b[half + 1:] = -1
    a = torch.ones(1, 1).expand(1, b.shape[0])
    torch.testing.assert_close(int8_slicing(a, b, 1), torch.ones(1, 1), atol=1e-6, rtol=0)
    # Constant-sign sums exceed even the final INT32 range.
    torch.testing.assert_close(int8_slicing(a[:, :half], b[:half], 1), torch.tensor([[float(half)]]), rtol=0, atol=0)


@pytest.mark.parametrize('device', (
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(
        os.environ.get('A3_GPU_TESTS') != '1', reason='requires an allocated SM80 CUDA device')),
))
def test_float64_slices_combine_extreme_exponents_and_preserve_zero_products(device):
    big, small, subnormal = float(2**1023), 2.**-1022, 2.**-1074
    cases = (
        ((big, 0.), (small, 0.), 1, 2.),
        ((subnormal, 0.), (big, 0.), 1, 2.**-51),
        ((big, 0.), (0., big), 1, 0.),
        ((big, 0., subnormal), (0., big, big), 3, 2.**-51),
        ((2 * subnormal, subnormal), (0., big), 3, 2.**-51),
        ((0., 0.), (big, 0.), 4, 0.),
    )
    for left, right, terms, value in cases:
        expected = torch.tensor([[value]], device=device)
        a = torch.tensor([left], dtype=torch.float64, device=device)
        b = torch.tensor([right], dtype=torch.float64, device=device)
        for x, y, count in ((a, b, terms), (b, a, 2 if terms == 3 else terms)):
            encoded = int8_encode_rhs(y.T, count)
            torch.testing.assert_close(int8_apply_rhs(x, encoded), expected, rtol=1e-7, atol=0)


@pytest.mark.parametrize('m,k,n', ((2, 0, 3), (0, 4, 3), (2, 4, 0)))
def test_empty_shapes_return_zero_fp32_and_int32(m, k, n):
    a, b = torch.zeros(m, k), torch.zeros(k, n)
    torch.testing.assert_close(int8_slicing(a, b, 4), torch.zeros(m, n))
    torch.testing.assert_close(int8_dot(a.to(torch.int8), b.to(torch.int8)), torch.zeros(m, n, dtype=torch.int32))


@pytest.mark.parametrize('terms', (0, 5, 2.5))
def test_reject_invalid_terms(terms):
    with pytest.raises(ValueError, match='terms'):
        int8_encode_rhs(torch.ones(1, 1), terms)


@pytest.mark.skipif(os.environ.get('A3_GPU_TESTS') != '1', reason='requires an explicitly allocated SM80 CUDA device')
def test_sm80_signed_mma_and_slices_match_cpu():
    a, b = _strided_pair(torch.int8)
    # Move backing storage, then reproduce the views: .cuda() on a sliced view
    # can compact it, defeating a test of non-unit SM80 load strides.
    def upload_view(x):
        dest = torch.empty_strided(x.shape, x.stride(), device='cuda', dtype=x.dtype)
        return dest.copy_(x)

    got = int8_dot(upload_view(a), upload_view(b)).cpu()
    torch.testing.assert_close(got, (a.long() @ b.long()).int(), atol=0, rtol=0)
    a, b = _strided_pair(torch.float32)
    for terms in range(1, 5):
        torch.testing.assert_close(int8_slicing(upload_view(a), upload_view(b), terms).cpu(),
                                   _slice_reference(a, b, terms), atol=4e-5, rtol=2e-5)
