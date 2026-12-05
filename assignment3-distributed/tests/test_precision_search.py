import json
from pathlib import Path

import numpy as np
import pytest
import torch

from a3.parallel.campaign import METRIC
from a3.parallel import precision_search as search


def test_gate_uses_reference_relative_fp32_allclose_and_rejects_nonfinite():
    ref = torch.tensor([0., 0., 1000., 1000., -1000., 0., float('inf')])
    got = torch.tensor([.001, .001001, 1001., 1001.0015, -1001., float('nan'), float('inf')])
    ok = torch.isclose(got, ref, atol=1e-3, rtol=1e-3) & torch.isfinite(got) & torch.isfinite(ref)
    assert search._search_metric(got.numpy(), ref.numpy())['outside'] == int((~ok).sum())
    # FP32 rounding at exactly the absolute tolerance must not reject this value.
    assert search._search_metric(got[:1].numpy(), ref[:1].numpy())['outside'] == 0
    assert METRIC(got.numpy(), ref.numpy())['fraction_outside'] == int((~ok).sum()) / ref.numel()
    assert METRIC(got[:1].numpy(), ref[:1].numpy())['fraction_outside'] == 0


def test_eight_layer_gate_detects_overwriting_accumulated_weight_gradients(tmp_path):
    data = search._search_inputs('pp', 'balanced', 734)
    full, _ = search.result_arrays('pp', data)
    # For B=5 and four microbatches, the last backward only sees the final row.
    last, _ = search.result_arrays('pp', {**data, 'x': data['x'][-1:]})
    reference = {k: t.numpy() for k, t in full.items()}
    broken = dict(reference)
    for name in ('linears.0.weight_grad', 'linears.7.weight_grad'):
        broken[name] = last[name].numpy()
    np.savez(tmp_path / 'sample-pp.npz', **broken)
    metrics = search._search_check(tmp_path, {('sample', 'pp'): reference})['sample']['pp']
    assert {k for k, m in metrics.items() if m['outside']} == {'linears.0.weight_grad', 'linears.7.weight_grad'}
    # Dropping a layer must fail the gate even when all remaining values match.
    broken = dict(reference)
    del broken['linears.4.weight_grad']
    np.savez(tmp_path / 'sample-pp.npz', **broken)
    with pytest.raises(ValueError, match='unexpected NPZ keys'):
        search._search_check(tmp_path, {('sample', 'pp'): reference})


def test_score_charges_slowest_rank_each_call_before_taking_median(tmp_path):
    for rank, times in enumerate(([9., 1., 1.], [1., 8., 1.])):
        (tmp_path / f'rank-{rank}.json').write_text(json.dumps({'tp': {'seconds': times}, 'pp': {'seconds': [2., 3., 4.]}}))
    timing, total = search._search_timing(tmp_path, repeats=3)
    assert timing['tp']['max_rank_seconds'] == [9., 8., 1.]
    assert total == 8. + 3.


@pytest.mark.parametrize('times', [[1., 2.], [1., 2., float('nan')], [1., 2., 0.]])
def test_incomplete_or_invalid_timings_do_not_win_search(tmp_path, monkeypatch, times):
    from a3.parallel import workers

    def export(*, out, **kwargs):
        out.parent.mkdir()
        out.write_bytes(b'# submission')
        return out, search.sha256(out)

    def spawn(fn, args):
        if fn is search._search_bench_rank:
            for rank in range(2):
                path = Path(args[3]) / f'rank-{rank}.json'
                path.write_text(json.dumps({task: {'seconds': times} for task in ('tp', 'pp')}))

    monkeypatch.setattr(search, 'export_submission', export)
    monkeypatch.setattr(workers, 'spawn_parallel', spawn)
    monkeypatch.setattr(search, '_search_check', lambda *args: {'balanced-337': {'tp': {'out': {'outside': 0}}}})
    report = search.search(policies=['ieee'], seeds=[337, 719], run=tmp_path / 'search', backend='gloo', repeats=3)
    assert report['winner'] is None
    assert 'incomplete or invalid rank timings' in report['candidates'][0]['error']
