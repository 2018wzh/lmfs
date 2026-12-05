import json
from dataclasses import asdict

import pytest

from a3.scripts import ddp_candidates as planner
from a3.tests.test_ddp_rescreen import _point, _result


def test_sweep_isolates_each_peak_and_attnres(capsys):
    planner.main(['sweep', '--attnres'])
    plan = json.loads(capsys.readouterr().out)
    presets = plan['presets']
    center = presets['muon-0.01']
    assert plan['total_budget_seconds'] == 5400
    assert presets['adamw-control'] == center | {'optimizer': 'adamw'}
    for rate in (.005, .015, .02):
        assert presets[f'muon-{rate:g}'] == center | {'muon_lr': rate}
    for lr in (.0015, .002):
        assert presets[f'aux-adam-{lr:g}'] == center | {'lr': lr}
    assert presets['no-v1-control'] == center | {'v1': 0.}
    assert presets['attnres-block'] == presets['no-v1-control'] | {'variant': 'attnres_block'}


def test_size_ranking_uses_equal_budgets_and_rejects_device_drift(tmp_path):
    presets, budget, cadence, seed = planner.candidates('sizes', adam_lr=.0015, muon_lr=.015)
    for index, (name, preset) in enumerate(presets.items()):
        run = tmp_path / name
        run.mkdir()
        meta = {'preset': asdict(preset), 'seed': seed, 'budget_seconds': budget,
                'valid_every_seconds': cadence, 'formal': False, 'world_size': 2, 'branch_id': 0,
                'backend': 'nccl', 'validation': 'official', 'assets': 'owt', 'code': 'release',
                'environment': {'torch': 'same'}, 'cuda_devices': [{'uuid': 'GPU-a'}, {'uuid': 'GPU-b'}]}
        rows = [_point(step, loss=7 + index - step * .2, elapsed=step * cadence, terminal=step == 8)
                for step in range(1, 9)]
        result = _result(*rows) | {'published_checkpoint_step': 8, 'branch_id': 0}
        (run / 'run.json').write_text(json.dumps(meta))
        (run / 'result.json').write_text(json.dumps(result))
    report = planner._rank_sizes(tmp_path, presets, budget, cadence, seed)
    assert [row['candidate'] for row in report['observed_ranking']] == ['d329', 'd581', 'd937', 'xl']
    assert report['observed_ranking'][0]['last8_slope_nll_per_hour'] == pytest.approx(-2.4)
    meta['cuda_devices'][1]['uuid'] = 'GPU-c'
    (run / 'run.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='same physical pair'):
        planner._rank_sizes(tmp_path, presets, budget, cadence, seed)
