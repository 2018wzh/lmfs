import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from a3.matrix import compare_curves, estimate
from a3.presets import get_preset, get_recipe
from a3.train.schedule import WeightAverage, accum_at, lr_ratio
from a3.tracking import init_tracking, log_resume_metrics, log_validation_metrics


@pytest.mark.parametrize('name,expected', [('d329', 373_867_520), ('xl', 1_577_115_200), ('2p7b', 2_680_588_800)])
def test_real_preset_parameter_counts(name, expected):
    sizes = estimate(get_preset(name))
    assert sizes['unique_params'] == expected and sizes['tokens_per_update'] == 65536


@pytest.mark.parametrize('width', [512, 768, 1024])
def test_width_separates_depth_and_keeps_head_width(width):
    p = get_recipe('mup_width', width=width, lr_scale=.5)
    assert p.layers == 24 and p.head_dim == 64 and p.width == width
    assert p.ff * 1024 == 2816 * width
    assert p.optimizer == 'adamw' and p.lr == 1.5e-4
    with pytest.raises(ValueError, match='fixed depth'):
        get_recipe('mup_width', width=width, depth=24)


def test_lr_and_batch_schedules():
    assert lr_ratio(.01, 'cosine') == .5
    assert lr_ratio(.02, 'cosine') == 1
    assert lr_ratio(1., 'cosine') == .1
    assert math.isclose(lr_ratio(.8, 'wsd_end'), .55)
    assert math.isclose(lr_ratio(.61, 'wsd_early'), .955)
    assert math.isclose(lr_ratio(.8, 'wsd_early'), .1)
    for recipe, progress, tokens in [('batch_warm', .099, 32768), ('batch_warm', .1, 65536),
                                      ('batch_grow', .59, 65536), ('batch_grow', .6, 131072),
                                      ('microbatch4', .3, 65536)]:
        p = get_recipe(recipe)
        assert 2 * p.seq * p.microbatch * accum_at(p, progress) == tokens


def test_ema_exact_semigroup_with_mixed_batches_and_restore_address():
    raw = torch.zeros(5, requires_grad=True)
    avg = WeightAverage('ema', {'raw': SimpleNamespace(tensor=raw)}, 32, block=2)
    addr = raw.data_ptr()
    with torch.no_grad():
        raw.fill_(4.)
    avg.after_update(1200)
    avg.after_update(2000)
    with avg.validation_weights():
        assert raw.data_ptr() == addr
        torch.testing.assert_close(raw, torch.full_like(raw, 2.))
    assert raw.data_ptr() == addr
    torch.testing.assert_close(raw, torch.full_like(raw, 4.))


def test_lawa_distinct_time_points_tail_and_raw_restore():
    raw = torch.zeros((3, 2), requires_grad=True)
    avg = WeightAverage('lawa', {'raw': SimpleNamespace(tensor=raw)}, 32, block=2)
    for step in range(1, 7):
        with torch.no_grad():
            raw.fill_(float(step))
        avg.before_validation(step)
        with torch.no_grad():
            raw.fill_(9.)
        avg.before_validation(step)
    with avg.validation_weights():
        torch.testing.assert_close(raw, torch.full_like(raw, 4.5))
    torch.testing.assert_close(raw, torch.full_like(raw, 9.))


def test_curves_align_at_shared_tokens_and_elapsed_seconds(tmp_path):
    parallel, serial = tmp_path / 'parallel', tmp_path / 'serial'
    for path, rows in ((parallel, [(10, 1, 4), (30, 5, 2)]), (serial, [(10, 1, 4), (20, 3, 3)])):
        path.mkdir()
        metrics = [{'kind': 'valid', 'step': i, 'tokens': tokens, 'elapsed_seconds': elapsed, 'loss': loss}
                   for i, (tokens, elapsed, loss) in enumerate(rows, 1)]
        (path / 'metrics.jsonl').write_text('\n'.join(map(json.dumps, metrics)), encoding='utf-8')
    report = compare_curves((parallel, serial))
    for axis, cutoff in (('tokens', 20), ('elapsed_seconds', 3)):
        assert report[axis]['shared_cutoff'] == cutoff
        points = report[axis]['points']
        assert points[str(parallel)] == {'loss': 3., 'observed': False, 'steps': [1, 2]}
        assert points[str(serial)] == {'loss': 3., 'observed': True, 'steps': [2]}


def test_curve_rollback_ignores_the_abandoned_tail(tmp_path):
    writer = init_tracking(tmp_path, config={}, provider='local')
    point2 = log_validation_metrics(writer, 2, 10., tokens=20, loss=5.)
    old = log_validation_metrics(writer, 4, 20., tokens=40, loss=4.)
    target = tmp_path / 'result.json'
    target.write_text(json.dumps({'branch_id': 0, 'validation': [point2, old]}), encoding='utf-8')
    branch = log_resume_metrics(writer, 2, 21., parent_validation=[point2], checkpoint='generation-2')
    new = log_validation_metrics(writer, 4, 25., tokens=40, loss=3.)
    log_validation_metrics(writer, 5, 27., tokens=50, loss=0., timely=False)
    for _ in range(2):
        report = compare_curves([tmp_path])
        assert report['tokens']['shared_cutoff'] == 40
        assert report['tokens']['points'][str(tmp_path)]['loss'] == 3.
        # The second comparison uses the current branch's authoritative results.
        target.write_text(json.dumps({'branch_id': branch['branch_id'], 'validation': [point2, new]}),
                          encoding='utf-8')
    events = [json.loads(line) for line in writer['path'].read_text().splitlines()]
    assert [event['event_id'] for event in events] == list(range(5))
    assert events[1] == old and events[2]['parent_checkpoint_step'] == 2


def test_estimate_counts_scan_and_checkpoint_boundaries_from_effective_sites():
    p = get_preset('d329', tiny=True)
    scan = estimate(replace(p, variant='deltanet', layers=1, local=1))
    assert scan['attention_pairs_per_sequence_before_document_masks'] == 0
    dense = estimate(replace(p, layers=5, recompute=True, recompute_every=2))
    assert dense['recompute_blocks'] == 3
    assert dense['fp32_checkpoint_boundary_bytes_per_microbatch'] == 4 * p.microbatch * p.seq * p.width * 3
