from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from a3.parallel.math_ops import ReferenceOps
from a3.parallel.pp import microbatch_slices, pp_forward_backward


@pytest.mark.parametrize(('count', 'sizes'), [(1, (5,)), (2, (3, 2)), (4, (2, 1, 1, 1)), (8, (1, 1, 1, 1, 1))])
def test_microbatch_slices(count, sizes):
    start = 0
    expected = []
    for size in sizes:
        expected.append(slice(start, start + size))
        start += size
    assert microbatch_slices(5, count) == tuple(expected)


@pytest.mark.parametrize(('batch', 'count'), [(0, 4), (-1, 4), (5, 0), (5, -1)])
def test_microbatch_slices_reject_nonpositive(batch, count):
    with pytest.raises(ValueError, match='positive'):
        microbatch_slices(batch, count)


@pytest.mark.parametrize(('schedule', 'group', 'message'), [
    ('bw_priority', 3, 'dw_group'), ('bw_priority', 0, 'dw_group'), ('bw_priority', 2.0, 'dw_group'),
    ('gpipe', 2, 'bw_priority'), ('1f1b', 4, 'bw_priority'),
])
def test_pp_rejects_invalid_dw_group(schedule, group, message):
    with pytest.raises(ValueError, match=message):
        pp_forward_backward(0, 1, 1, (), 1, ReferenceOps(), device='cpu', schedule=schedule, dw_group=group)


def _pp_oracle(x, weights):
    x = x.double().requires_grad_()
    weights = tuple(w.double().requires_grad_() for w in weights)
    out = x
    for w in weights:
        out = F.gelu(F.linear(out, w), approximate='none')
    dx, *grads = torch.autograd.grad(1000 * out.sum(), (x, *weights))
    return out.detach(), dx, grads


def _check_local_grads(rank, actual, expected):
    indices = range(4 * rank, 4 * (rank + 1))
    assert set(actual) == {f'linears.{i}.weight' for i in indices}
    for i in indices:
        name = f'linears.{i}.weight'
        torch.testing.assert_close(
            actual[name], expected[i].float(), rtol=3e-5, atol=1e-3, msg=lambda msg: f'{name}: {msg}',
        )


def _check_collected(rank, result, oracle):
    out, dx, grads = result
    expected_out, expected_dx, expected_grads = oracle
    if rank == 0:
        assert out is None
        torch.testing.assert_close(dx, expected_dx.float(), rtol=3e-5, atol=2e-4)
    else:
        assert dx is None
        torch.testing.assert_close(out, expected_out.float(), rtol=3e-5, atol=2e-6)
    _check_local_grads(rank, grads, expected_grads)


class _RecordingDwOps(ReferenceOps):
    def __init__(self):
        self.rows_by_dst = {}

    def addmm(self, dst, a, b, role):
        assert role == 'dw'
        assert a.shape[1] == b.shape[0]
        self.rows_by_dst.setdefault(dst.data_ptr(), []).append(b.shape[0])
        super().addmm(dst, a, b, role)


class _NoWindowDwOps(_RecordingDwOps):
    accumulate_dw_window = None


class _OrderedDwOps(_RecordingDwOps):
    def accumulate_dw_window(self, dst, pairs):
        self.rows_by_dst.setdefault(dst.data_ptr(), []).append(tuple(b.shape[0] for _, b in pairs))
        for a, b in pairs:
            ReferenceOps.addmm(self, dst, a, b, 'dw')


def _check_pp_rank(rank, store_path):
    store = dist.FileStore(store_path, 2)
    dist.init_process_group('gloo', store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        batch, width = 5, 7
        generator = torch.Generator().manual_seed(212)
        x = torch.randn((width, batch), generator=generator).T
        weights = tuple(
            0.75 * torch.eye(width) + 0.30 * torch.randn((width, width), generator=generator)
            for _ in range(8)
        )
        local_weights = weights[4 * rank:4 * (rank + 1)]
        oracle = _pp_oracle(x, weights)
        ops = ReferenceOps()
        for schedule in ('1f1b', 'gpipe', 'bw_priority'):
            for count in (1, 2, 4, 8):
                result = pp_forward_backward(
                    rank, batch, width, local_weights, count, ops, device='cpu',
                    x=x if rank == 0 else None, collect=True, schedule=schedule, check_finite=True,
                )
                _check_collected(rank, result, oracle)

        seed = 92
        generator.manual_seed(seed)
        streamed_x = torch.stack([torch.randn(width, generator=generator) for _ in range(batch)])
        _, _, expected_grads = _pp_oracle(streamed_x, weights)
        out, dx, grads = pp_forward_backward(
            rank, batch, width, local_weights, 8, ops, device='cpu', schedule='bw_priority', seed=seed,
        )
        assert out is None and dx is None
        _check_local_grads(rank, grads, expected_grads)

        grouped_batch = 11
        grouped_x = torch.randn((width, grouped_batch), generator=generator).T
        grouped_oracle = _pp_oracle(grouped_x, weights)
        for count, dw_group, rows in [(9, 4, [6, 4, 1]), (16, 2, [2, 2, 2, 2, 2, 1]),
                                      (3, 4, [11]), (1, 4, [11]), (16, 8, [8, 3]),
                                      (16, 16, [11]), (16, 32, [11])]:
            recording_ops = _RecordingDwOps()
            result = pp_forward_backward(
                rank, grouped_batch, width, local_weights, count, recording_ops, device='cpu',
                x=grouped_x if rank == 0 else None, collect=True, schedule='bw_priority', dw_group=dw_group,
            )
            _check_collected(rank, result, grouped_oracle)
            assert recording_ops.rows_by_dst == {g.data_ptr(): rows for g in result[2].values()}

        ordered_args = dict(device='cpu', x=grouped_x if rank == 0 else None, collect=True, schedule='bw_priority')
        baseline = pp_forward_backward(rank, grouped_batch, width, local_weights, 10, ops, **ordered_args)
        for ordered_ops, updates in [(_NoWindowDwOps(), [2] + [1] * 9),
                                     (_OrderedDwOps(), [2, 1, 1, 1, (1, 1, 1, 1), (1, 1)])]:
            result = pp_forward_backward(rank, grouped_batch, width, local_weights, 10, ordered_ops,
                                         dw_group=4, dw_ordered=True, **ordered_args)
            _check_collected(rank, result, grouped_oracle)
            assert ordered_ops.rows_by_dst == {g.data_ptr(): updates for g in result[2].values()}
            for name, grad in result[2].items():
                torch.testing.assert_close(grad, baseline[2][name], atol=0, rtol=0)

        # Zero output with a single large weight: only rank 0's dX overflows.
        identity = torch.eye(width)
        first = 1e38 * identity if rank == 0 else identity
        with pytest.raises(FloatingPointError, match='nonfinite pipeline output or input gradient'):
            pp_forward_backward(
                rank, batch, width, (first, identity, identity, identity), 4, ops, device='cpu',
                x=torch.zeros((batch, width)) if rank == 0 else None, check_finite=True,
            )
    finally:
        dist.destroy_process_group()
        del store


def test_two_rank_pp_matches_fp64_autograd(tmp_path):
    mp.spawn(_check_pp_rank, args=(str(tmp_path / 'pp-store'),), nprocs=2)
