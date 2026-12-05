import os

import pytest
import torch

from a3.export import export_submission
from a3.parallel.gemm_kernels import cuda_gemm, cuda_ordered_dw
from a3.parallel.kernels import CPUProjectionOps, CUDAOps
from a3.parallel.math_ops import ReferenceOps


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


@pytest.mark.parametrize('device', (
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(
        os.environ.get('A3_GPU_TESTS') != '1', reason='requires an allocated SM80 CUDA device')),
))
@pytest.mark.parametrize('policy', ['ieee', 'int8_slicing4', 'int8_slicing4@32', 'ozaki2_7', 'ozaki2_7@32'])
def test_projection_out_rejects_invalid_buffers_and_writes_transposed_views(device, policy):
    ops = (CPUProjectionOps if device == 'cpu' else CUDAOps)(policy)
    a = torch.tensor([[1., 0.], [0., -1.]], device=device)
    b = torch.tensor([[2., 0., 3.], [0., 1., 0.]], device=device)
    expected = a @ b
    for rhs in (b, ops.prepare_rhs(b, 'forward')):
        for method in (ops.mm_into, ops.addmm):
            for out in (a.new_full((1, 3), 7), a.new_full((2, 3), 7, dtype=torch.float64),
                        a.new_full((1, 3), 7).expand(2, 3),
                        a.new_full((4,), 7).as_strided((2, 3), (1, 1))):
                before = out.clone()
                with pytest.raises(ValueError, match='out must'):
                    method(out, a, rhs, 'forward')
                torch.testing.assert_close(out, before)
            with pytest.raises(ValueError, match='out must'):
                method(torch.empty((2, 3), device='meta'), a, rhs, 'forward')
        out = a.new_empty((3, 2)).T
        ops.mm_into(out, a, rhs, 'forward')
        torch.testing.assert_close(out, expected)
        ops.addmm(out, a, rhs, 'forward')
        torch.testing.assert_close(out, 2 * expected)


def test_cpu_reference_out_never_resizes_or_broadcasts():
    ops = ReferenceOps()
    a, b, out = torch.ones((1, 2)), torch.ones((2, 3)), torch.full((2, 3), 7.)
    for method in (ops.mm_into, ops.addmm):
        with pytest.raises(ValueError, match='out must'):
            method(out, a, b, 'forward')
    torch.testing.assert_close(out, torch.full((2, 3), 7.))


@pytest.mark.skipif(os.environ.get('A3_GPU_TESTS') != '1', reason='requires an allocated SM80 CUDA device')
def test_projection_graph_separates_left_and_same_storage_rhs_dtypes():
    eager, graph = (CUDAOps('int8_slicing1', graph=enabled) for enabled in (False, True))
    rhs64 = torch.tensor([[2.**120]], dtype=torch.float64, device='cuda')
    rhs32 = rhs64.view(torch.float32).as_strided((1, 1), (1, 1))
    a32 = torch.tensor([[2.**-120]], device='cuda')
    a64 = torch.tensor([[2.**-160]], dtype=torch.float64, device='cuda')
    for a, b, product in ((a32, rhs64, 1.), (a64, rhs64, 2.**-40),
                          (a32, rhs32, 0.), (a32, rhs64, 1.)):
        z, y = graph.linear_gelu(a, b)
        want_z, want_y = eager.linear_gelu(a, b)
        torch.testing.assert_close(z, torch.full_like(z, product), atol=0, rtol=1e-7)
        torch.testing.assert_close(z, want_z, atol=0, rtol=0)
        torch.testing.assert_close(y, want_y, atol=0, rtol=0)


@pytest.mark.parametrize('option', ['policy', 'pp_policy'])
@pytest.mark.parametrize('policy', ['int8_slicing0', 'ozaki2_8', 'int8_slicing3:ieee', 'ieee:bad:ieee'])
def test_invalid_precision_never_exported(tmp_path, policy, option):
    with pytest.raises(ValueError, match='precision policy'):
        export_submission(group='unit', out=tmp_path / 'result.py', **{'policy': 'ieee', option: policy})


def test_unsupported_combinations_are_explicit(tmp_path):
    with pytest.raises(ValueError, match='CUDA'):
        CPUProjectionOps('int8_slicing3:tf32x3:ozaki2_12')
    with pytest.raises(ValueError, match='epilogue'):
        export_submission(group='unit', policy='ozaki2_16', gelu_epilogue=True, out=tmp_path / 'result.py')
    with pytest.raises(ValueError, match='epilogue'):
        export_submission(group='unit', policy='ieee', pp_policy='ozaki2_16', gelu_epilogue=True,
                          out=tmp_path / 'result.py')


@pytest.mark.parametrize(('chunks', 'backend'), [(1, 'nccl'), (2, 'ipc'), (4, 'auto')])
def test_async_row_sum_requires_chunking_and_standard_collectives(tmp_path, chunks, backend):
    with pytest.raises(ValueError, match='row overlap'):
        export_submission(group='unit', policy='ieee', row_chunks=chunks, row_backend=backend, row_overlap=True,
                          out=tmp_path / 'result.py')


@pytest.mark.parametrize('settings', [dict(pp_dw_group=2), dict(pp_dw_ordered=True),
                                      dict(pp_dw_group=2, pp_schedule='bw_priority',
                                           pp_policy='fp16_acc32', pp_dw_ordered=True)])
def test_export_rejects_unsupported_pp_dw_windows(tmp_path, settings):
    with pytest.raises(ValueError, match='dW'):
        export_submission(group='unit', policy='ieee', out=tmp_path / 'result.py', **settings)


@pytest.mark.skipif(os.environ.get('A3_GPU_TESTS') != '1', reason='requires an allocated SM80 CUDA device')
@pytest.mark.parametrize(('width', 'rows', 'window'), [(37, 19, 3), (128, 64, 4), (128, 64, 16)])
def test_cuda_ordered_dw_matches_sequential_ieee(width, rows, window):
    rng = torch.Generator(device='cuda').manual_seed(337)
    def rand(*shape):
        return torch.randn(shape, generator=rng, device='cuda')
    pairs = [(rand(rows, width).T, rand(rows, 2 * width)[:, ::2]) for _ in range(window)]
    actual = rand(width, width)
    expected = actual.clone()
    for a, b in pairs:
        cuda_gemm(a, b, 'ieee', out=expected, accumulate=True)
    cuda_ordered_dw(actual, pairs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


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
