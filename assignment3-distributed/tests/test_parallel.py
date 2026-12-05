import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from a3.parallel.diagnostics import compare_arrays
from a3.parallel.math_ops import ReferenceOps, exact_gelu, exact_gelu_backward, layer_norm, layer_norm_backward


@pytest.mark.parametrize('scale', (0.0, 1e-5, 1.0, 1e3))
def test_explicit_gelu_and_affine_norm(scale):
    x = (torch.tensor([[2.0, -7.0, 0.0], [1.0, 1.0, 1.0], [0.0, -2.0, 3.0]]) * scale).T
    dy = torch.tensor([[1.0, -2.0, 0.5], [5.0, 2.0, -4.0], [-2.0, 1.0, 4.0]])
    x64 = x.double().requires_grad_()
    y64 = F.gelu(x64)
    dx64, = torch.autograd.grad(y64, x64, dy.double())
    torch.testing.assert_close(exact_gelu(x), y64.float(), atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(exact_gelu_backward(x, dy), dx64.float(), atol=2e-6, rtol=1e-5)
    w = torch.tensor([1.0, 0.8, -1.2], dtype=torch.float32)
    b = torch.tensor([0.3, -5.0, 7.0], dtype=torch.float32)
    w64, b64 = w.double().requires_grad_(), b.double().requires_grad_()
    ln64 = F.layer_norm(x64, (3,), w64, b64, 1e-5)
    expected = torch.autograd.grad(ln64, (x64, w64, b64), dy.double())
    ln, tape = layer_norm(x, w, b)
    torch.testing.assert_close(ln, ln64.float(), atol=2e-6, rtol=1e-5)
    for actual, exp in zip(layer_norm_backward(dy, w, tape), expected, strict=True):
        torch.testing.assert_close(actual, exp.float(), atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize('device', (
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(
        os.environ.get('A3_GPU_TESTS') != '1', reason='requires an allocated SM80 CUDA device')),
))
@pytest.mark.parametrize('width', (2, 4))
def test_affine_layer_norm_extreme_magnitudes_and_vjp(device, width):
    peak = float(2**64)
    large = torch.finfo(torch.float32).max
    x = torch.tensor([[peak, -peak, 0., 0.][:width], [large] * width], device=device)
    w, b = x.new_ones(width), x.new_zeros(width)
    dy = x.new_tensor([[1., 3., 4., -2.], [1., 3., 4., -2.]])[:, :width]
    x64, w64, b64 = (item.double().requires_grad_() for item in (x, w, b))
    centered = x64 - x64.mean(dim=-1, keepdim=True)
    expected = centered * (centered.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt() * w64 + b64
    expected_vjp = torch.autograd.grad(expected, (x64, w64, b64), dy.double())
    y, tape = layer_norm(x, w, b)
    torch.testing.assert_close(y, expected.float(), atol=0, rtol=2e-6)
    for actual, exp in zip(layer_norm_backward(dy, w, tape), expected_vjp, strict=True):
        torch.testing.assert_close(actual, exp.float(), atol=1e-25, rtol=2e-6)


def test_reference_gqa_accumulates_shared_kv_gradients():
    ops = ReferenceOps()
    q = torch.zeros(1, 2, 2, 1)
    k = torch.zeros(1, 1, 2, 1)
    v = torch.tensor([[[[1.], [3.]]]])
    y, tape = ops.attention(q, k, v)
    torch.testing.assert_close(y, torch.full_like(q, 2.))
    dq, dk, dv = ops.attention_backward(torch.ones_like(y), tape)
    torch.testing.assert_close(dq, torch.zeros_like(q))
    torch.testing.assert_close(dk, torch.zeros_like(k))
    torch.testing.assert_close(dv, torch.full_like(v, 2.))


def test_reference_gqa_strided_multihead_vjp_matches_unshared_oracle():
    ops = ReferenceOps()
    gen = torch.Generator().manual_seed(833)
    q, k, v = (torch.randn(shape, generator=gen).transpose(1, 2)
               for shape in ((2, 3, 4, 3), (2, 5, 2, 3), (2, 5, 2, 2)))
    q64, k64, v64 = (item.double().requires_grad_() for item in (q, k, v))
    expanded_k = k64.repeat_interleave(2, dim=1)
    expanded_v = v64.repeat_interleave(2, dim=1)
    expected = ((q64 @ expanded_k.transpose(-2, -1)) / 3**.5).softmax(-1) @ expanded_v
    dy = torch.randn(expected.shape, generator=gen)
    expected_vjp = torch.autograd.grad(expected, (q64, k64, v64), dy.double())
    y, tape = ops.attention(q, k, v)
    torch.testing.assert_close(y, expected.float())
    for actual, exp in zip(ops.attention_backward(dy, tape), expected_vjp, strict=True):
        torch.testing.assert_close(actual, exp.float())


def test_ieee_noncontiguous_near_cancellation_and_addmm():
    ops = ReferenceOps()
    a = torch.tensor([[1e-2, 1e3, 1e3, -1e3, -1e3], [2.0, -1.0, 1.0, 8.0, 0.5]]).T
    b = torch.tensor([[1.0, -1.0, 2.0, 0.0, 1.0], [1e-4, 1e-4, 1e-4, 1e-4, 1e-4]])
    expected = (b.double() @ a.double()).float()
    torch.testing.assert_close(ops.mm(b, a, 'forward'), expected, atol=3e-5, rtol=1e-6)
    dx = torch.zeros_like(expected)
    ops.addmm(dx, b, a, 'dw')
    ops.addmm(dx, b, a, 'dw')
    torch.testing.assert_close(dx, 2 * expected, atol=6e-5, rtol=1e-6)


def test_accuracy_report_boundaries_and_nonfinite():
    reference = np.array([0, 500, 1], np.float32)
    actual = np.array([0, 500.004, 1.05], np.float32)
    m = compare_arrays(actual, reference, elements=2)
    assert m['fraction_outside'] == 1 / 3
    assert list(m['absolute_only_fraction_outside'].values()) == [2 / 3, 1 / 3, 0.0]
    actual[0] = np.inf
    m = compare_arrays(actual, reference, elements=2)
    assert m['nonfinite'] == 1 and m['max_abs'] is None and m['fraction_outside'] == 2 / 3
