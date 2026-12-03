import pytest
import torch

from a3.export import export_submission
from a3.parallel.kernels import CPUProjectionOps


def test_role_precision_buffers_and_weight_orientations():
    ops = CPUProjectionOps('int8_slicing1:int8_slicing4:ieee')
    rng = torch.Generator().manual_seed(336)
    a, w = (torch.randn(shape, generator=rng) for shape in ((5, 7), (7, 7)))
    w.mul_(torch.arange(1, 8).square())  # row and column maxima differ
    exact = a @ w.T
    quantized = ops.mm(a, ops.prepare_rhs(w.T, 'forward'), 'forward')
    assert (quantized - exact).abs().max() > 0.01
    torch.testing.assert_close(quantized, ops.mm(a, w.T, 'forward'), rtol=0, atol=0)
    rhs = ops.prepare_rhs(w, 'dx')
    for part in (a[:2], a[2:]):
        out = torch.empty(7, part.size(0)).T
        ops.mm_into(out, part, rhs, 'dx')
        torch.testing.assert_close(out, part @ w, rtol=2e-4, atol=0.006)
    old = quantized.clone()
    ops.addmm(quantized, a, w.T, 'dw')
    torch.testing.assert_close(quantized, old + exact)


@pytest.mark.parametrize('policy', ['int8_slicing0', 'ozaki2_8', 'int8_slicing3:ieee', 'ieee:bad:ieee'])
def test_invalid_precision_never_exported(tmp_path, policy):
    with pytest.raises(ValueError, match='precision policy'):
        export_submission(group='unit', policy=policy, out=tmp_path / 'result.py')


def test_unsupported_combinations_are_explicit(tmp_path):
    with pytest.raises(ValueError, match='CUDA'):
        CPUProjectionOps('int8_slicing3:tf32x3:ozaki2_12')
    with pytest.raises(ValueError, match='epilogue'):
        export_submission(group='unit', policy='ozaki2_16', gelu_epilogue=True, out=tmp_path / 'result.py')


@pytest.mark.parametrize('mode', ['int8_slicing1', 'ozaki2_7'])
@pytest.mark.parametrize('block', [32, 64, 128])
def test_k_block_scaling_preserves_tail_beside_outlier(mode, block):
    # A large disjoint value erases the last dot term on a single shared grid.
    a = torch.zeros(1, block + 1)
    b = torch.zeros(block + 1, 1)
    a[0, 0], a[0, -1], b[-1, 0] = 1e8, 1., 2.
    assert CPUProjectionOps(mode).mm(a, b, 'dx').item() == 0.
    ops = CPUProjectionOps(f'{mode}@{block}')
    for rhs in (b, ops.prepare_rhs(b, 'dx')):
        torch.testing.assert_close(ops.mm(a, rhs, 'dx'), a @ b)
