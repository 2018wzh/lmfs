import math

import pytest
import torch

from a3.owt import SlotSampler
from a3.train import rescreen_probes as probes


def test_xl_offsets_interleave_rank_batches_across_epoch():
    seq, n = 9, 43
    count = seq * n + 1
    cursor = n - 2
    serial = SlotSampler(count, seq, seed=336, cursor=cursor).take(0, 1, 16).tolist()
    for microbatch in (1, 2):
        samplers = [SlotSampler(count, seq, seed=336, cursor=cursor) for _ in range(2)]
        rank_batches = [[sampler.take(rank, 2, microbatch).tolist() for _ in range(8 // microbatch)]
                        for rank, sampler in enumerate(samplers)]
        assert probes._interleave_offsets(rank_batches) == serial
        assert all(sampler.cursor == cursor + 16 and sampler.epoch == 1 for sampler in samplers)
    assert probes._epoch_offsets(n, seq) == serial


def test_xl_stream_compares_full_chunk_tail_and_applied_delta(tmp_path, monkeypatch):
    monkeypatch.setattr(probes, '_STREAM_ELEMENTS', 2)
    name = 'layers.3.projection'
    initial = torch.tensor([2., 4., 8.])
    p = initial.clone()
    initial_grads = {name: torch.tensor([2., 4., 3.])}

    def update(grads, lr, _norm, *, clip):
        p.sub_(grads[name] * (lr * clip))

    with (tmp_path / 'raw').open('w+b', buffering=0) as raw, \
            (tmp_path / 'gradient').open('w+b', buffering=0) as gradient, \
            (tmp_path / 'delta').open('w+b', buffering=0) as delta:
        files = raw, gradient, delta
        reference = probes._XLStream(files, capture=True)
        reference.wrap(update, {name: p})(initial_grads, .25, 1.)
        p.copy_(initial)
        p[-1] += 1  # A wrong starting weight on the one-element tail.
        trial = probes._XLStream(files, capture=False)
        trial.wrap(update, {name: p})(initial_grads, .25, 1.)
        result = probes._aggregate_comparison([trial.compare])

    assert trial.mismatched == 1
    assert result['gradient']['global']['relative_l2'] == 0
    assert result['parameter_delta']['global']['relative_l2'] == pytest.approx(4 / math.sqrt(29))
    assert result['parameter_delta']['layers']['layers.3']['max_abs'] == 1
    assert result['parameter_delta']['anomalous_layers'] == ['layers.3']
