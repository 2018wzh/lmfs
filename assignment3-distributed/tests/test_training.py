import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from a3.assets import atomic_json
from a3.parallel.workers import parallel_group
from a3.presets import get_preset
from a3.train.checkpoint import Checkpoints
from a3.train.loop import TinyCorpus, Trainer, validate
from a3.train.schedule import BUDGET_SECONDS, TrainingClock, last8
from a3.wandb_config import init_wandb, log_training_metrics, log_validation_metrics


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
    mp.spawn(_restart_worker, args=(str(tmp_path),), nprocs=2)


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
    writer = init_wandb(tmp_path, config={}, enabled=True)
    log_training_metrics(writer, 1, 1.25, loss=math.log(41), grad_norm=0.2)
    log_validation_metrics(writer, 1, 2.0, loss=3.0, grad_norm=0.2, shape=[6, 9])
    assert writer['url'] is None
    rows = [json.loads(line) for line in (tmp_path / 'metrics.jsonl').read_text().splitlines()]
    assert [r['event_id'] for r in rows] == [0, 1]
    assert rows[0]['loss'] == math.log(41) and rows[1]['shape'] == [6, 9]
    assert all(r['utc'].endswith('+00:00') for r in rows)
