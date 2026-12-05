import os
from dataclasses import replace

import pytest
import torch

from a3.presets import get_recipe
from a3.train.model import Model
from a3.train.int8_gemm import grouped_int8_mm
from a3.train.ops import int8_linear


def _dequantized_rows(x):
    # Independent oracle: materialize dequantized groups, then use a single FP64 GEMM.
    rows = []
    for group in x.detach().cpu().float().split(64, dim=1):
        peak = group.abs().amax(1, keepdim=True)
        quantized = (group / torch.where(peak == 0, 1., peak) * 127.).round().clamp(-127, 127)
        rows.append(quantized.double() * (peak.double() / 127.))
    return torch.cat(rows, dim=1)


def _product(a, rows, dtype):
    return (_dequantized_rows(a) @ _dequantized_rows(rows).T).to(dtype)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    os.environ.get('A3_GPU_TESTS') != '1', reason='requires an allocated A100'))])
@pytest.mark.parametrize('int8_dw', [False, True])
def test_projection_values_and_gradients_reencode_transposes_and_tails(device, int8_dw):
    if device == 'cuda':
        assert torch.cuda.get_device_capability() == (8, 0)
    rng = torch.Generator().manual_seed(925)
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    # All three contraction lengths cross a group boundary. Include strided inputs,
    # unequal group ranges, a zero-scale group, and one all-zero weight row.
    x = torch.randn(3, 23, 146, generator=rng)[..., ::2]
    x[..., 64:] *= .002
    x[0, 0, :64] = 0
    w = torch.randn(67, 73, generator=rng)
    w[0] = 0
    x = x.to(device=device, dtype=dtype).requires_grad_()
    w = w.to(device).requires_grad_()
    dy = torch.randn(3, 23, 134, generator=rng).to(device=device, dtype=dtype)[..., ::2]
    y = int8_linear(x, w, int8_dw=int8_dw)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    x2, dy2 = x.reshape(-1, 73), dy.reshape(-1, 67)
    expected_y = _product(x2, w, dtype).reshape(y.shape)
    expected_dx = _product(dy2, w.T, dtype).reshape(x.shape)
    if int8_dw:
        expected_dw = _product(dy2.T, x2.T, torch.float32)
    else:
        expected_dw = (dy2.cpu().bfloat16().double().T @ x2.detach().cpu().bfloat16().double()).float()
    for result, expected in ((y, expected_y), (dx, expected_dx), (dw, expected_dw)):
        # FP32 group summation can land on the other side of a BF16 rounding boundary.
        rtol = .008 if expected.dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(result.cpu(), expected, atol=2e-5, rtol=rtol)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    os.environ.get('A3_GPU_TESTS') != '1', reason='requires an allocated A100'))])
@pytest.mark.parametrize('big,small', [(1e37, 1e-20), (2.**126, 2.**-149), (2.**-80, 2.**-69)])
def test_int8_rescales_large_small_and_subnormal_groups(device, big, small):
    if device == 'cuda':
        assert torch.cuda.get_device_capability() == (8, 0)
    a = torch.tensor([[big, 0.], [0., 0.]], dtype=torch.float32, device=device)
    b = torch.tensor([[small, 0.]], dtype=torch.float32, device=device)
    expected = (a.cpu().double() @ b.cpu().double().T).float()
    for x, y, ref in ((a, b, expected), (b, a, expected.T)):
        actual = grouped_int8_mm(x, y, out_dtype=torch.float32)
        torch.testing.assert_close(actual.cpu(), ref, rtol=2e-7, atol=0)


def test_int8_dw_accumulates_microbatches_in_fp32():
    rng = torch.Generator().manual_seed(944)
    w = torch.randn(5, 7, generator=rng).requires_grad_()
    expected = torch.zeros_like(w)
    for _ in range(3):
        x = torch.randn(11, 7, generator=rng, dtype=torch.bfloat16)
        dy = torch.randn(11, 5, generator=rng, dtype=torch.bfloat16)
        int8_linear(x, w, int8_dw=True).backward(dy)
        expected.add_(_product(dy.T, x.T, torch.float32))
    torch.testing.assert_close(w.grad, expected, atol=2e-6, rtol=2e-6)


def test_model_ablation_changes_only_projection_weight_gradients():
    models = [Model(replace(get_recipe(recipe, tiny=True), layers=1), 'cpu', seed=137)
              for recipe in ('jetfire', 'jetfire_int8_dw')]
    p = models[0].preset
    ids = torch.randint(p.vocab, (2, p.seq + 1), generator=torch.Generator().manual_seed(77))
    losses = []
    for model in models:
        nll, _, _, _ = model.losses(ids, training=True)
        losses.append(nll.detach())
        nll.mean().backward()
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    for key, first in models[0].params.items():
        second = models[1].params[key]
        a, b = first.tensor.grad, second.tensor.grad
        assert first.tensor.dtype == second.tensor.dtype == a.dtype == b.dtype == torch.float32
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        if first.role == 'hidden':  # Q/K/V/O and FFN up/gate/down.
            assert not torch.equal(a, b), key
        else:
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    with torch.no_grad():
        changed = ids.clone()
        changed[:, 5:] = (changed[:, 5:] + 1) % p.vocab
        other_nll, _, _, _ = models[0].losses(changed, training=False)
        torch.testing.assert_close(other_nll[:, :4], losses[0][:, :4], rtol=0, atol=0)


@pytest.mark.parametrize('change', [{'variant': 'cola'}, {'variant': 'moe'}, {'projection_precision': 'int4'}])
def test_unsupported_projection_modes_are_rejected(change):
    with pytest.raises(ValueError, match='projection'):
        replace(get_recipe('jetfire', tiny=True), **change)
