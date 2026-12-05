import json
import math
import os
import sys
import time
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from a3.assets import atomic_json
from a3.parallel.workers import parallel_group, spawn_parallel
from a3.presets import get_preset
from a3.train.checkpoint import Checkpoints
from a3.train.loop import TinyCorpus, Trainer, validate
from a3.train.schedule import BUDGET_SECONDS, TrainingClock, last8
from a3.tracking import init_tracking, log_training_metrics, log_validation_metrics


def _compare(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _compare(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for x, y in zip(left, right, strict=True):
            _compare(x, y)
    else:
        assert left == right


def _restart_worker(rank, root):
    p = replace(get_preset('d329', tiny=True), layers=2, average='ema', sharded=True, doc=True, mtp=.1)
    dataset = TinyCorpus(p, 'train'), TinyCorpus(p, 'valid')
    torch.set_num_threads(1)
    with parallel_group(rank, 2, 'gloo') as device:
        def new():
            return Trainer(p, *dataset, rank=rank, size=2, device=device, seed=336)

        def steps(trainer, count):
            for _ in range(count):
                idx = trainer.step_count
                trainer.update(lr=p.lr * (idx + 1) / 4, accum=p.accum, progress=idx / 4)
                if trainer.step_count in (2, 4):
                    row = validate(trainer.model, trainer.valid, trainer.average, trainer.step_count, rank, 2, device)
                    trainer.history.append({**row, 'step': trainer.step_count})

        clock = TrainingClock(time.time(), time.monotonic())
        state = lambda m: m.state_dict(clock, 'run', 900, {})
        continuous = new()
        steps(continuous, 4)
        restarted = new()
        steps(restarted, 2)
        check = Checkpoints(root, {'assets': 'tiny-tag', 'preset': p.name})
        check.save(2, state(restarted))
        restarted.close()
        resumed = new()
        resumed.load_state_dict(check.load())
        steps(resumed, 2)
        expect, actual = state(continuous), state(resumed)
        for key in ('step', 'tokens', 'cursor', 'epoch', 'raw', 'optimizer', 'average', 'validation'):
            _compare(expect[key], actual[key])
        left = continuous.sampler.take(rank, 2, p.microbatch)
        right = resumed.sampler.take(rank, 2, p.microbatch)
        assert (left == right).all()
        continuous.close()
        resumed.close()


def test_checkpoint_replay_ema_and_next_batch(tmp_path):
    spawn_parallel(_restart_worker, args=(str(tmp_path),))


def test_checkpoint_unpublished_mismatch_and_corruption(tmp_path):
    out = Checkpoints(tmp_path, {'data': 'a'})
    previous = out.save(1, {'step': 1, 'payload': torch.arange(8)})
    current = out.save(2, {'step': 2, 'payload': torch.arange(16)})
    orphan = current.parent.parent / 'unpublished'
    orphan.mkdir()
    atomic_json(orphan / 'manifest.json', {'generation': 'unpublished'})
    with pytest.raises(ValueError, match='not published'):
        out.load(orphan / 'manifest.json')
    assert out.load()['step'] == 2
    with pytest.raises(ValueError, match='identity mismatch'):
        Checkpoints(tmp_path, {'data': 'b'}).load()
    shard = current.parent / 'rank-0.pt'
    with shard.open('r+b') as f:
        f.seek(-1, os.SEEK_END)
        end = f.read(1)
        f.seek(-1, os.SEEK_END)
        f.write(bytes([end[0] ^ 1]))
    with pytest.raises(ValueError, match='Invalid checkpoint shard'):
        out.load()
    assert out.load(previous)['step'] == 1


def test_last_eight_distinct_timely_formal_points():
    points = [{'step': i, 'loss': float(i), 'elapsed_seconds': i * 900, 'formal': True} for i in range(1, 10)]
    extras = [{'step': 9, 'loss': 1e-12, 'elapsed_seconds': 9000, 'formal': True},
              {'step': 10, 'loss': 1e-12, 'elapsed_seconds': BUDGET_SECONDS + 1, 'formal': True},
              {'step': 11, 'loss': 1e-12, 'elapsed_seconds': 9900, 'formal': False}]
    assert last8(points + extras) == 5.5
    assert last8(points[:7] + extras[1:]) is None


def test_resume_clock_never_benefits_from_wall_clock_rollback(monkeypatch):
    from a3.train import schedule

    monkeypatch.setattr(schedule.time, 'monotonic', lambda: 120.)
    monkeypatch.setattr(schedule.time, 'time', lambda: 950.)
    clock = TrainingClock(900., 100., {'start_utc': 800., 'elapsed_seconds': 200.})
    assert clock.elapsed() == 220.
    monkeypatch.setattr(schedule.time, 'time', lambda: 850.)
    monkeypatch.setattr(schedule.time, 'monotonic', lambda: 121.)
    assert clock.elapsed() == 221.


def test_local_metrics_survive_online_failure(tmp_path, monkeypatch):
    def broken(**kwargs):
        raise OSError('online unavailable')

    monkeypatch.setitem(sys.modules, 'wandb', SimpleNamespace(init=broken))
    monkeypatch.setenv('WANDB_DIR', str(tmp_path))
    writer = init_tracking(tmp_path, config={}, provider='wandb')
    log_training_metrics(writer, 1, 1.25, loss=math.log(41), grad_norm=0.2)
    log_validation_metrics(writer, 1, 2.0, loss=3.0, grad_norm=0.2, shape=[6, 9])
    assert writer['url'] is None
    rows = [json.loads(line) for line in (tmp_path / 'metrics.jsonl').read_text().splitlines()]
    assert [r['event_id'] for r in rows] == [0, 1]
    assert rows[0]['loss'] == math.log(41) and rows[1]['shape'] == [6, 9]
    assert all(r['utc'].endswith('+00:00') for r in rows)
    with pytest.raises(RuntimeError, match=r'wandb initialization failed \(OSError\)'):
        init_tracking(tmp_path, config={}, provider='wandb', required=True)


def _reject_update_worker(rank, backend, graph, sharded=False):
    p = replace(get_preset('d329', tiny=True), layers=2, average='tail_ema', graph=graph,
                sharded=sharded)
    torch.set_num_threads(1)
    with parallel_group(rank, 2, backend) as device:
        corpora = [TinyCorpus(p, split) for split in ('train', 'valid')]
        trainer = Trainer(p, *corpora, rank=rank, size=2, device=device, seed=12)
        clock = TrainingClock(time.time(), time.monotonic())
        def snapshot():
            return deepcopy(trainer.state_dict(clock, 'run', 900, {}))

        def update(target, progress, lr):
            return target.update(lr=lr, accum=p.accum, progress=progress)

        poison = torch.zeros((), dtype=torch.int32, device=device)
        backward = trainer._backward

        def checked_backward(*args):
            sums = backward(*args)
            sums[0] = torch.where(poison == 1, math.nan, sums[0])
            return sums

        trainer._backward = checked_backward
        hook = trainer.model.embedding.register_hook(
            lambda grad: torch.where(poison == 2, math.inf, grad))

        def reject(mode, committed):
            if rank == 1:
                poison.fill_(mode)
            with pytest.raises(FloatingPointError, match='Nonfinite'):
                update(trainer, .8, p.lr)
            assert trainer._next is None
            actual = snapshot()
            for key in ('step', 'tokens', 'cursor', 'epoch', 'raw', 'optimizer', 'average', 'last_gradient'):
                _compare(actual[key], committed[key])
            poison.zero_()

        try:
            reject(1, snapshot())
            first = update(trainer, .76, p.lr)
            committed = snapshot()
            for mode in (1, 2):
                reject(mode, committed)
            rate = p.lr * 1.7
            recovered = update(trainer, .8, rate)
            assert trainer.step_count == trainer.optim.step_count.item() == 2

            reference = Trainer(replace(p, graph='eager'), *corpora, rank=rank, size=2, device=device, seed=12)
            try:
                for actual, expected in ((first, update(reference, .76, p.lr)),
                                         (recovered, update(reference, .8, rate))):
                    assert actual['loss'] == pytest.approx(expected['loss'], abs=2e-3)
                    assert actual['grad_norm'] == pytest.approx(expected['grad_norm'], abs=2e-2)
                for name, param in trainer.model.params.items():
                    torch.testing.assert_close(param.tensor, reference.model.params[name].tensor,
                                               atol=2e-4, rtol=1e-3, msg=name)
            finally:
                reference.close()
        finally:
            hook.remove()
            trainer.close()


def test_ddp_rejects_rank_local_nonfinite_before_committing():
    spawn_parallel(_reject_update_worker, args=('gloo', 'eager'))


@pytest.mark.parametrize(('graph', 'sharded'), [
    pytest.param('compute', False, id='compute'),
    pytest.param('optim', False, id='optim'),
    pytest.param('full', False, id='full'),
    pytest.param('full', True, id='full-sharded'),
])
def test_graph_ddp_rejects_rank_local_nonfinite_before_commit(graph, sharded):
    if os.environ.get('A3_GPU_TESTS') != '1':
        pytest.skip('needs the allocated A100 pair')
    from a3.gpu_ready import require_allocated_a100

    require_allocated_a100()
    spawn_parallel(_reject_update_worker, args=('nccl', graph, sharded))


def test_live_prefetch_rollback_and_state_rejection():
    p = replace(get_preset('d329', tiny=True), layers=1, accum=1, average='ema')
    data = [TinyCorpus(p, split) for split in ('train', 'valid')]
    options = dict(rank=0, size=1, device=torch.device('cpu'), seed=12)
    clock = TrainingClock(time.time(), time.monotonic())
    live, fresh = (Trainer(p, *data, **options) for _ in range(2))
    state = lambda t: deepcopy(t.state_dict(clock, 'run', 900, {}))
    step = lambda t: t.update(lr=p.lr, accum=p.accum, progress=.5)
    try:
        step(live)
        prior = state(live)
        step(live)
        before = state(live)
        invalid = deepcopy(prior)
        invalid['epoch'] += 1
        with pytest.raises(ValueError, match='sampler epoch/cursor'):
            live.load_state_dict(invalid)
        for key in ('step', 'tokens', 'cursor', 'raw', 'optimizer', 'average'):
            _compare(state(live)[key], before[key])
        assert live._next is not None
        live.load_state_dict(prior)
        fresh.load_state_dict(prior)
        _compare(step(live), step(fresh))
        for key in ('step', 'tokens', 'cursor', 'raw', 'optimizer', 'average'):
            _compare(state(live)[key], state(fresh)[key])
    finally:
        live.close()
        fresh.close()


def test_late_terminal_validation_is_diagnostic_and_does_not_save(tmp_path, monkeypatch):
    from a3.train import loop

    p = replace(get_preset('d329', tiny=True), layers=1, accum=1)
    start = SimpleNamespace(elapsed=0.)

    class Clock:
        floor = 0.
        start_utc = 0.

        def __init__(self, *_):
            pass

        def elapsed(self):
            return start.elapsed

    original_update = loop.Trainer.update

    def update(self, **options):
        row = original_update(self, **options)
        start.elapsed = 84.
        return row

    def validate(*args):
        start.elapsed = 101.
        return {'shape': [6, 9], 'rank_shapes': [[6, 9]], 'loss': 3.}

    monkeypatch.setattr(loop, 'TrainingClock', Clock)
    monkeypatch.setattr(loop.Trainer, 'update', update)
    monkeypatch.setattr(loop, 'validate', validate)
    plan = loop.training_plan(p, backend='gloo', tiny_data=True, budget_seconds=100, valid_every_seconds=80,
                              validation_reserve_seconds=10, checkpoint_reserve_seconds=5, logger='local')
    settings = {**plan, 'preset': asdict(p), 'run': str(tmp_path), 'manifest': None, 'formal': False,
                'backend': 'gloo', 'seed': 42, 'entry_wall': 0., 'entry_monotonic': 0.,
                'resume': None, 'wandb_project': 'test', 'wandb_entity': None,
                'validation': 'tiny', 'asset_sha': 'test', 'code_sha': 'test', 'preset_source': None,
                'legacy_preset_defaults': {}}
    loop.train_rank(0, 1, settings, torch.device('cpu'))
    result = json.loads((tmp_path / 'result.json').read_text())
    assert result['status'] == 'incomplete_final_checkpoint'
    assert result['terminal_validation_step'] is result['published_checkpoint_step'] is None
    assert result['validation_count'] == 0 and result['validation'][0]['timely'] is False
    assert not (tmp_path / 'checkpoints/current.json').exists()
    step = json.loads((tmp_path / 'metrics.jsonl').read_text().splitlines()[0])
    assert step['elapsed_seconds'] == 84. and step['committed_progress'] == .84
