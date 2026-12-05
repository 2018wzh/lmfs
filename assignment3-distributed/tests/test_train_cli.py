import json
import sys
import time
from dataclasses import asdict, replace

import pytest

from a3.__main__ import main
from a3.presets import RECIPES, get_preset, get_recipe
from a3.train.loop import _formal_deadline, launch_train


def _cli(monkeypatch, run, *options):
    monkeypatch.setattr(sys, 'argv', ['a3', 'train', '--preview', '--run', str(run), *map(str, options)])
    main()
    assert not run.exists()


def test_from_run_preserves_xl_recipe_and_reports_legacy_defaults(tmp_path, monkeypatch, capsys):
    source = tmp_path / 'source'
    source.mkdir()
    p = replace(get_preset('xl'), schedule='wsd_end', local=1024)
    before = asdict(p)
    for key in ('recompute_every', 'muon_lr', 'wsd_start'):
        before.pop(key)
    (source / 'run.json').write_text(json.dumps({'preset': before, 'seed': 337}), encoding='utf-8')
    run = tmp_path / 'preview'
    _cli(monkeypatch, run, '--formal', '--wandb', '--expected-architecture', 'xl', '--validation', 'official',
         '--from-run', source, '--seed', 337)
    result = json.loads(capsys.readouterr().out)
    assert result['seed'] == 337 and result['preset'] == asdict(p) and result['resume'] is None
    assert result['budget_seconds'] == 28800 and result['valid_every_seconds'] == 900
    assert result['validation_targets'] == 1_048_576
    assert result['legacy_preset_defaults'] == {'recompute_every': 1, 'muon_lr': .02, 'wsd_start': .6}


@pytest.mark.parametrize('change,match', [({'layers': 4}, 'architecture'), ({'bogus': 0}, 'unknown fields'),
                                         ({'lr': float('nan')}, 'finite and positive'), ({'lr': 0.}, 'finite and positive'),
                                         ({'kv_heads': 0}, 'positive'), ({'average': 'x'}, 'average'),
                                         ({'batch_schedule': 'x'}, 'batch_schedule'), ({'schedule': 'x'}, 'schedule'),
                                         ({'graph': 'x'}, 'graph'), ({'recompute_every': 0}, 'positive')])
def test_invalid_frozen_configs_never_preview(tmp_path, monkeypatch, capsys, change, match):
    config = tmp_path / 'preset.json'
    config.write_text(json.dumps(asdict(get_preset('xl')) | change), encoding='utf-8')
    run = tmp_path / 'preview'
    expected = ('--expected-architecture', 'xl') if 'layers' in change else ()
    with pytest.raises(SystemExit, match='2'):
        _cli(monkeypatch, run, '--formal', '--wandb', '--validation', 'official', '--config', config, *expected)
    assert match in capsys.readouterr().err and not run.exists()


def test_explicit_config_is_complete_while_history_may_fill_new_defaults(tmp_path, monkeypatch, capsys):
    config = tmp_path / 'preset.json'
    raw = asdict(get_preset('xl'))
    del raw['recompute_every']
    config.write_text(json.dumps(raw), encoding='utf-8')
    with pytest.raises(SystemExit, match='2'):
        _cli(monkeypatch, tmp_path / 'preview', '--config', config)
    assert 'missing fields' in capsys.readouterr().err


@pytest.mark.parametrize('options,match', [
    (('--formal', '--wandb', '--validation', 'official', '--budget-seconds', '24'), 'fixed 28800'),
    (('--formal', '--wandb', '--validation', 'official', '--resume', 'unused'), 'must start from scratch'),
    (('--budget-seconds', '10', '--steps', '2'), 'not allowed'),
    (('--from-run', 'missing', '--resume', 'also-missing'), 'cannot be used'),
    (('--config', 'missing', '--scale', 'tiny'), 'architecture overrides'),
    (('--preset', 'xl', '--config', 'missing'), 'not allowed'),
    (('--tiny-data', '--scale', 'full'), 'requires --scale tiny'),
    (('--from-run', 'missing'), 'run.json'),
])
def test_preview_rejects_incompatible_flags(tmp_path, monkeypatch, capsys, options, match):
    run = tmp_path / 'preview'
    with pytest.raises(SystemExit, match='2'):
        _cli(monkeypatch, run, *options)
    assert match in capsys.readouterr().err and not run.exists()


@pytest.mark.parametrize('size', ['d157', 'd329', 'd581', 'd937'])
def test_formal_preview_accepts_other_model_sizes(tmp_path, monkeypatch, capsys, size):
    _cli(monkeypatch, tmp_path / 'preview', '--formal', '--validation', 'official', '--preset', size)
    result = json.loads(capsys.readouterr().out)
    assert result['preset']['name'] == size and result['resume'] is None
    assert result['budget_seconds'] == 28800 and result['valid_every_seconds'] == 900
    assert result['logger'] == 'swanlab'


def test_formal_requires_wandb_evidence_before_allocating(tmp_path):
    run = tmp_path / 'train'
    with pytest.raises(ValueError, match='--wandb-verified-run'):
        launch_train(get_preset('d329'), run=run, data=tmp_path, backend='nccl',
                     formal=True, validation='official')
    assert not run.exists()


def test_expired_formal_budget_does_not_enter_training():
    with pytest.raises(ValueError, match='deadline expired'):
        with _formal_deadline(time.time() + 30, time.monotonic() - 28801):
            pytest.fail('A clock rollback must not extend the training budget')


def test_tiny_preview_and_direct_full_rejection(tmp_path, monkeypatch, capsys):
    run = tmp_path / 'preview'
    _cli(monkeypatch, run, '--scale', 'tiny', '--tiny-data', '--backend', 'gloo', '--budget-seconds', 20,
         '--valid-every-seconds', 5)
    result = json.loads(capsys.readouterr().out)
    assert result['time_mode'] == 'wallclock' and result['valid_every_seconds'] == 5
    assert result['validation_windows'] == 6 and result['preset']['seq'] == 9
    with pytest.raises(ValueError, match='complete window'):
        launch_train(get_preset('xl'), run=run, data=tmp_path, backend='gloo', tiny_data=True)
    assert not run.exists()


def test_registered_recipes_have_valid_presets():
    for name in RECIPES:
        p = get_recipe(name)
        assert p.n_kv > 0
    assert get_preset('xl').kv_heads is None and get_preset('xl').n_kv == 25
