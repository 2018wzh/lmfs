import json
from argparse import Namespace

import numpy as np
import pytest

from a3.export import export_submission
from a3.parallel.campaign import METRIC, PP_SWEEP, _require_accuracy, _stress_gate, run_campaign
from a3.parallel.diagnostics import compare_arrays
from a3.parallel.precision_search import _search_timing


def test_pp_qualifies_and_times_even_if_tp_fails(tmp_path):
    exported, _ = export_submission(group='isolated', policy='ieee', out=tmp_path / 'submission.py')
    module = tmp_path / 'broken_tp.py'
    module.write_bytes(exported.read_bytes())
    with module.open('a', encoding='utf-8') as out:
        out.write('\ndef tensor_parallelism_main(*args, **kwargs):\n    raise ValueError("broken TP")\n')

    def run(task, phase, *, accuracy=None):
        return run_campaign(Namespace(task=task, phase=phase, backend='gloo', shapes='tiny', data=tmp_path,
                                      module=module, run=tmp_path / f'{task}-{phase}', repeats=2,
                                      accuracy=accuracy, ieee_reference=None, pp_sweep=task == 'pp' and phase == 'accuracy',
                                      keep_official_output=False))

    tp = run('tp', 'accuracy')
    assert tp['status'] == 'error' and 'broken TP' in tp['error']
    pp = run('pp', 'accuracy')
    assert pp['status'] == 'passed'
    assert pp['official_status'] == 'not_run' and pp['official_passed'] is None
    assert pp['submission_sha256'] == tp['submission_sha256']
    record = tmp_path / 'pp-accuracy/report.json'
    for n in PP_SWEEP:
        checks = pp['accuracy'][f'sweep-{n}']
        # Absolute/relative elementwise stress misses near zero are recorded
        # as IEEE calibration; a missing or wrong accumulated dW is not.
        assert len(checks) == 9
        assert all(m['relative_l2'] < 1e-5 for m in checks.values())
    bench = run('pp', 'bench', accuracy=record)
    assert bench['status'] == 'passed'
    assert len(bench['timing']['max_rank_seconds']) == 2
    assert all(len(rank['seconds']) == 2 for rank in bench['timing']['per_rank'])

    for key, value in {'task': 'tp', 'submission_sha256': 'wrong', 'data_sha256': 'wrong',
                       'shapes': 'official'}.items():
        with pytest.raises(ValueError, match='Bench requires a passed accuracy report'):
            _require_accuracy(record, {**bench, key: value})

    incomplete = tmp_path / 'incomplete.json'
    del pp['accuracy']['sweep-16']
    incomplete.write_text(json.dumps(pp), encoding='utf-8')
    with pytest.raises(ValueError, match='complete per-case tensor evidence'):
        _require_accuracy(incomplete, bench)


def test_stress_relative_gate_requires_both_metrics_and_finite_tensors():
    def case(fraction, maximum, *, nonfinite=0, tensor='out', relative_l2=1e-6):
        metric = METRIC(np.ones(5, dtype=np.float32), np.ones(5, dtype=np.float32))
        metric.update(fraction_outside=fraction, max_normalized_error=maximum,
                      nonfinite=nonfinite, relative_l2=relative_l2)
        return {'cancellation-337': {tensor: metric}}

    ieee = case(0.2, 3.0)
    assert _stress_gate(ieee, calibrate=True) == 'calibration'
    assert _stress_gate(case(0.1, 3.0), ieee) == 'ieee_relative'
    assert _stress_gate(case(0.1, 3.1), ieee) == 'failed'
    assert _stress_gate(case(0.3, 2.0), ieee) == 'failed'
    assert _stress_gate(case(0.1, 2.0, tensor='dw_grad'), ieee) == 'failed'
    assert _stress_gate(case(0.1, None, nonfinite=1), ieee, calibrate=True) == 'failed'
    assert _stress_gate(case(.1, 2., relative_l2=2e-5), ieee) == 'failed'
    assert _stress_gate(case(.0, .5, relative_l2=2e-5), calibrate=True) == 'failed'
    del ieee['cancellation-337']['out']['relative_l2']
    assert _stress_gate(ieee, calibrate=True) == 'failed'


def test_calibration_cannot_qualify_a_zeroed_nonzero_weight_gradient():
    reference = np.array([4., 5.], dtype=np.float32)
    official = {'out': METRIC(reference, reference)}
    stress = {'out': official['out'], 'linears.0.weight_grad': METRIC(np.zeros_like(reference), reference)}
    assert official['out']['fraction_outside'] == 0
    assert _stress_gate({'cancellation-337': stress}, calibrate=True) == 'failed'


def test_calibration_for_zero_reference_uses_absolute_error():
    expected = np.zeros(1, dtype=np.float32)
    good = METRIC(np.array([.001], dtype=np.float32), expected)
    bad = METRIC(np.nextafter(np.array([.001], dtype=np.float32), np.float32(np.inf)), expected)
    assert good['reference_is_zero'] and good['relative_l2'] is None
    assert _stress_gate({'balanced-337': {'out': good}}, calibrate=True) == 'passed'
    assert _stress_gate({'balanced-337': {'out': bad}}, calibrate=True) == 'failed'


def test_partial_rank_samples_cannot_supply_benchmark_result(tmp_path):
    for rank in range(2):
        (tmp_path / f'rank-{rank}.json').write_text(json.dumps({'pp': {'seconds': [0.25, 0.2]}}))
    with pytest.raises(ValueError, match='incomplete or invalid rank timings'):
        _search_timing(tmp_path, ('pp',), repeats=3)


def test_proxy_and_stricter_diagnostic_are_counted_separately():
    reference = np.array([100., 0.], dtype=np.float32)
    actual = np.array([100.02, 0.], dtype=np.float32)
    metrics = METRIC(actual, reference)
    assert metrics['fraction_outside'] == 0
    assert metrics['diagnostic_fraction_outside'] == 0.5


def test_diagnostics_take_global_maximum_and_keep_nonfinite_in_denominator():
    reference = np.zeros(2, dtype=np.float32)
    actual = np.array([0., .002], dtype=np.float32)
    report = compare_arrays(actual, reference, atol=.001, rtol=0, elements=1)
    assert report['max_normalized_error'] == pytest.approx(2.)
    assert report['fraction_outside'] == .5
    actual[1] = np.nan
    report = compare_arrays(actual, reference, atol=.001, rtol=0, elements=1)
    assert report['max_normalized_error'] is None and report['nonfinite'] == 1
    assert report['fraction_outside'] == .5


@pytest.mark.parametrize('sizes,kwargs', [(0, {}), (1, {'rtol': np.inf}), (1, {'atol': np.nan}),
                                         (1, {'diagnostic_rtol': np.nan})])
def test_diagnostics_reject_empty_arrays_and_nonfinite_thresholds(sizes, kwargs):
    inputs = np.zeros(sizes, dtype=np.float32)
    with pytest.raises(ValueError, match='Invalid diagnostic'):
        compare_arrays(inputs, inputs, **kwargs)
