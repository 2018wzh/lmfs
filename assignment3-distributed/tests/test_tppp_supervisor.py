import json
import os
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from a3.assets import PP_NAMES, TP_NAMES
from a3.parallel import campaign
from a3.scripts import tppp_12h as sup


linux_only = pytest.mark.skipif(sys.platform != 'linux', reason='supervisor uses Linux process groups')


def _new(tmp_path, wall=time.time, **options):
    root = tmp_path / 'run'
    root.mkdir(exist_ok=True)
    return sup.Supervisor(tmp_path / 'data', root, Path(sup.__file__).resolve().parents[1], (), (),
                          wall=wall, **options)


@pytest.mark.parametrize('target_busy', [False, True])
def test_only_configured_physical_gpus_gate_the_assignment(tmp_path, monkeypatch, target_busy):
    run = _new(tmp_path, gpu_indices=(2, 3))
    run.env = {'A3_ALLOCATED_GPUS': '1'}
    names = {i: f'GPU-0000000{i}-1111-2222-3333-444444444444' for i in (2, 3, 4)}
    inventory = run.root / 'inventory'
    processes = run.root / 'processes'
    inventory.mkdir()
    processes.mkdir()
    (inventory / 'stdout.log').write_text(''.join(
        f'{i},{name},00000000:0{i}:00.0,NVIDIA A100-SXM4-80GB,81920,{8192 if i == 4 else 4}\n'
        for i, name in names.items()
    ))
    (processes / 'stdout.log').write_text(f'{names[4]},8080,8192\n' +
                                        (f'{names[3]},8081,6\n' if target_busy else ''))
    monkeypatch.setattr(run, '_plain', lambda _, args, end: (
        inventory if args[1].startswith('--query-gpu') else processes))
    if target_busy:
        with pytest.raises(ValueError, match='assigned GPUs are in use'):
            run.check_assignment(100)
    else:
        assert run.check_assignment(100) == [names[2], names[3]]
        assert run.env['CUDA_VISIBLE_DEVICES'] == f'{names[2]},{names[3]}'
        assert [device['index'] for device in run.state['hardware']['targets']] == [2, 3]
    with pytest.raises(ValueError, match='resume requires the original'):
        _new(tmp_path, gpu_indices=(4, 5))


def test_preflight_repair_keeps_original_clock_and_pair(tmp_path):
    prior = _new(tmp_path, gpu_indices=(2, 3), wall=lambda: 1000.)
    prior.data.mkdir()
    for name, _, _ in sup.NPZ_FILES.values():
        (prior.data / name).touch()
    failed = prior.root / 'report.json'
    sup.atomic_json(failed, {**prior.state, 'status': 'preflight_failed',
                             'input_identity': sup._asset_identity(prior.data)})
    retry = tmp_path / 'retry'
    retry.mkdir()
    opts = dict(retry_preflight=failed, wall=lambda: 1100.)
    repaired = sup.Supervisor(prior.data, retry, prior.package, (), (), gpu_indices=(2, 3), **opts)
    assert repaired.state['t0'] == 1000.
    assert repaired.state['deadline'] == 1000. + sup.HOURS_SECONDS
    wrong_pair = tmp_path / 'wrong-pair'
    wrong_pair.mkdir()
    with pytest.raises(ValueError, match='same pinned pair'):
        sup.Supervisor(prior.data, wrong_pair, prior.package, (), (), gpu_indices=(4, 5), **opts)


def _frozen(settings):
    return {k.removeprefix('FROZEN_').lower(): v for k, v in settings.manifest_settings().items()}


def _bench(settings, samples, *, task='tp', digest='submission', accuracy=None):
    rank_times = ([s * .9 for s in samples], samples)
    return {'status': 'passed', 'task': task, 'phase': 'bench', 'backend': 'nccl', 'shapes': 'official',
            'submission_sha256': digest, 'data_sha256': sup.NPZ_FILES[task][2],
            'frozen_settings': _frozen(settings), 'repeats': len(samples),
            'accuracy_report': accuracy or {'file': 'accuracy.json', 'sha256': 'a' * 64},
            **campaign._bench_protocol(task, 'official'),
            'timing': {'max_rank_seconds': samples, 'median_seconds': statistics.median(samples),
                       'stdev_seconds': statistics.pstdev(samples), 'per_rank': [
                {'seconds': ts, 'cuda_peak_bytes': [{'allocated': 20 + rank, 'reserved': 32}] * len(ts),
                 'checked_warmup_seconds': 1.5,
                 'checked_warmup_peak_bytes': [{'allocated': 24 + rank, 'reserved': 40}]}
                for rank, ts in enumerate(rank_times)]}}


def _accuracy(task, digest, *, sweep=False, settings=sup.BASELINE):
    official, stress = campaign._case_plan(official=True, sweep=sweep)
    expected = np.ones(2, dtype=np.float32)
    names = TP_NAMES if task == 'tp' else PP_NAMES
    tensors = {'out': campaign.METRIC(expected, expected),
               **{name + '_grad': campaign.METRIC(expected, expected) for name in names}}
    return {'status': 'passed', 'task': task, 'phase': 'accuracy', 'backend': 'nccl', 'shapes': 'official',
            'submission_sha256': digest, 'data_sha256': sup.NPZ_FILES[task][2], 'frozen_settings': _frozen(settings),
            'accuracy_rule': campaign.ACCURACY_RULE, 'official_passed': True, 'official_status': 'passed',
            'seeds': list(campaign.SEEDS), 'ieee_reference': None, 'stress_gate': 'passed',
            'synthetic_shapes': {key: shapes[task] for key, shapes in campaign._CASES.items()},
            'pp_sweep': campaign._sweep_spec() if sweep else None,
            'accuracy': {case[0]: {k: m.copy() for k, m in tensors.items()} for case in official + stress}}


@linux_only
def test_timeout_wins_over_a_passing_report_and_excludes_all_its_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(sup, 'CLEANUP_SECONDS', .7)
    run = _new(tmp_path)
    for settings, samples, hang in ((sup.BASELINE, [2., 3.], False),
                                    (replace(sup.BASELINE, policy='tf32x3'), [.1, .2], True)):
        candidate = run.candidate('tp', settings)
        run.state['jobs'][candidate + '/accuracy'] = [
            dict(status='passed', task='tp', candidate=candidate, kind='accuracy', purpose='initial',
                 variant='standard', max_normalized_error=.5, report='accuracy.json')]
        report = _bench(settings, samples)
        command = ('import sys,time; from pathlib import Path; p=Path(sys.argv[1]); '
                   '(p / "campaign" / "official-incomplete").mkdir(parents=True); '
                   '(p / "campaign" / "official-incomplete" / "partial.npz").touch(); '
                   '(p / "campaign" / "report.json").write_text(sys.argv[2]); '
                   'time.sleep(30 if sys.argv[3] == "hang" else 0)')

        def verify(directory, code, timed_out):
            path = directory / 'campaign' / 'report.json'
            parsed = json.loads(path.read_text())
            status, reason = sup._campaign_result(parsed, returncode=code, timed_out=timed_out, task='tp', phase='bench',
                digest='submission', settings=settings, repeats=2, stderr='', accuracy_evidence=report['accuracy_report'])
            result = {'status': status, 'reason': reason, 'purpose': 'initial', 'report': run.rel(path)}
            if status == 'passed':
                result['timing'] = parsed['timing']
            return result

        result = run.run_job(candidate + '/bench', 'tp-float',
            [sys.executable, '-c', command, '{job}', json.dumps(report), 'hang' if hang else 'exit'],
            time.time() + 1.5, validate=verify, task='tp', candidate=candidate, kind='bench')
        assert result['status'] == ('timeout' if hang else 'passed')
        assert not (run.root / result['directory'] / 'campaign' / 'official-incomplete').exists()
    assert [(row['candidate'], row['max_rank_seconds'], row['peak_cuda_bytes'], row['peak_reserved_cuda_bytes'])
            for row in run.ranking('tp')] == [(sup.BASELINE.key('tp'), [2., 3.], 25, 40)]


@linux_only
def test_resume_keeps_original_deadlines_completed_jobs_and_budget_decisions(tmp_path):
    clock = [10_000.]

    def wall():
        return clock[0]

    run = _new(tmp_path, wall)
    completed = run.run_job('test/done', 'preflight', [sys.executable, '-c', 'print(79)'], clock[0] + 12)
    assert completed['status'] == 'passed'
    with run.stage('retest') as (retest_end, done):
        assert not done
        assert retest_end == 10_000. + 43_200 - 1_800
        clock[0] = retest_end - 5
        skipped = run.run_job('test/not-enough-time', 'retest', [sys.executable, '-c', 'raise SystemExit(37)'],
                              retest_end, estimate=1.)
        assert skipped['status'] == 'budget_skipped'
        assert not (run.root / 'jobs' / 'test' / 'not-enough-time').exists()
    clock[0] += 2
    resumed = _new(tmp_path, wall)
    assert resumed.state['deadline'] == 10_000. + 43_200
    with resumed.stage('retest') as (end, done):
        assert done and end == retest_end
    end = resumed.state['deadline'] + 500
    no_run = [sys.executable, '-c', 'raise SystemExit(37)']
    assert resumed.run_job('test/done', 'preflight', no_run, end)['directory'] == completed['directory']
    assert resumed.run_job('test/not-enough-time', 'retest', no_run, end)['status'] == 'budget_skipped'
    clock[0] = resumed.state['deadline'] - 2
    outside = resumed.run_job('test/new', 'final', no_run, end)
    assert outside['status'] == 'budget_skipped'
    assert outside['slot_deadline'] == resumed.state['deadline']


@linux_only
def test_resume_retries_only_interrupted_work_and_keeps_final_output(tmp_path):
    run = _new(tmp_path)
    key = 'final/interrupted'
    directory = run.root / 'jobs' / key / '01'
    temp = directory / 'campaign' / 'stress-scratch'
    temp.mkdir(parents=True)
    (temp / 'partial.npz').touch()
    run.state['jobs'][key] = [{'key': key, 'status': 'running', 'directory': run.rel(directory)}]
    output = run.root / 'official-tp.npz'
    output.write_bytes(b'accepted TP output')
    run.state['jobs']['final/accepted'] = [{'key': 'final/accepted', 'status': 'passed', 'output': run.rel(output)}]
    run.finish('interrupted')

    resumed = _new(tmp_path)
    resumed.recover()
    assert output.read_bytes() == b'accepted TP output'
    assert not temp.exists()
    assert resumed.result(key) is None
    result = resumed.run_job(key, 'final', [sys.executable, '-c', 'print(19)'], time.time() + 12)
    assert [rec['status'] for rec in resumed.state['jobs'][key]] == ['interrupted', 'passed']
    assert (resumed.root / result['directory'] / 'stdout.log').read_text().strip() == '19'
    assert resumed.result('final/accepted')['output'] == output.name


def test_calibrated_candidate_binds_the_ieee_report_and_code(tmp_path):
    module = tmp_path / 'ieee.py'
    module.write_bytes(b'# IEEE submission')
    baseline = _accuracy('tp', sup.sha256(module))
    baseline_path = tmp_path / 'ieee.json'
    digest = 'd' * 64
    settings = replace(sup.BASELINE, policy='tf32x3')
    candidate = _accuracy('tp', digest, settings=settings)
    expected = np.array([1e4, 0.], dtype=np.float32)
    baseline.update(module=str(module), stress_gate='calibration')
    baseline['accuracy']['cancellation-337']['out'] = campaign.METRIC(
        np.array([1e4, .002], dtype=np.float32), expected)
    sup.atomic_json(baseline_path, baseline)
    candidate.update(stress_gate='ieee_relative',
                     ieee_reference={'file': str(baseline_path.resolve()), 'sha256': sup.sha256(baseline_path)})
    candidate['accuracy']['cancellation-337']['out'] = campaign.METRIC(
        np.array([1e4, .0015], dtype=np.float32), expected)
    kwargs = dict(returncode=0, timed_out=False, task='tp', phase='accuracy', digest=digest,
                  settings=settings, repeats=1, stderr='')
    assert sup._campaign_result(candidate, **kwargs) == ('passed', None)
    baseline_path.write_bytes(baseline_path.read_bytes() + b' ')
    assert sup._campaign_result(candidate, **kwargs) == ('error', 'IEEE calibration report changed')
    candidate['ieee_reference']['sha256'] = sup.sha256(baseline_path)
    module.write_bytes(b'# changed')
    assert sup._campaign_result(candidate, **kwargs) == ('error', 'IEEE calibration submission changed')


@pytest.mark.parametrize('missing', ['tp_gradient', 'pp_sweep', 'old_rule', 'gross_error'])
def test_accuracy_report_needs_complete_current_precision_evidence(missing):
    task = 'pp' if missing == 'pp_sweep' else 'tp'
    digest = 'd' * 64
    kwargs = dict(returncode=0, timed_out=False, task=task, phase='accuracy', digest=digest,
                  settings=sup.BASELINE, repeats=1, stderr='', sweep=task == 'pp')
    report = _accuracy(task, digest, sweep=task == 'pp')
    assert sup._campaign_result(report, **kwargs) == ('passed', None)
    if missing == 'tp_gradient':
        del report['accuracy']['official']['ffn.fc2.weight_grad']
    elif missing == 'pp_sweep':
        del report['accuracy']['sweep-16']
    elif missing == 'old_rule':
        del report['accuracy_rule']
    else:
        weight = report['accuracy']['cancellation-337']['ffn.fc2.weight_grad']
        weight.update(relative_l2=1., fraction_outside=1., max_abs=1., max_normalized_error=500.)
        report['stress_gate'] = 'calibration'
    assert sup._campaign_result(report, **kwargs)[0] == 'error'


def test_diagnostic_timing_cannot_qualify_for_campaign():
    report = _bench(sup.BASELINE, [2.])
    report['timing_protocol'] = 'unaligned_diagnostic'
    status, _ = sup._campaign_result(report, returncode=0, timed_out=False, task='tp', phase='bench',
                                     digest='submission', settings=sup.BASELINE, repeats=1, stderr='',
                                     accuracy_evidence=report['accuracy_report'])
    assert status == 'error'


def test_matrix_reserves_one_full_bench_and_ignores_terminal_jobs(tmp_path, monkeypatch):
    clock = [0.]
    run = _new(tmp_path, lambda: clock[0])
    failed = replace(sup.BASELINE, policy='tf32x3')
    stage = 'tp-float'
    terminal_key = sup._campaign_key(stage, run.candidate('tp', failed), 'accuracy')
    run.state['jobs'][terminal_key] = [{'status': 'error'}]

    def estimate(task, kind, repeats=0, **kwargs):
        return 90 if kind == 'accuracy' else 90 + 30 * repeats

    launches = []

    def execute(stage, task, key, settings, kind, deadline, *, repeats=3, **kwargs):
        cost = estimate(task, kind, repeats) + sup.CLEANUP_SECONDS
        assert deadline - clock[0] > cost
        launches.append((key, kind, repeats if kind == 'bench' else None))
        clock[0] += cost
        return {'status': 'passed'}

    monkeypatch.setattr(run, 'estimate', estimate)
    monkeypatch.setattr(run, 'campaign', execute)
    run.matrix(stage, 'tp', [failed, sup.BASELINE], 255.)
    assert launches == [(sup.BASELINE.key('tp'), 'accuracy', None), (sup.BASELINE.key('tp'), 'bench', 1)]


def test_incomplete_abba_cannot_splice_in_later_unpaired_sample(tmp_path):
    run = _new(tmp_path)
    a = run.candidate('tp', sup.BASELINE)
    b = run.candidate('tp', replace(sup.BASELINE, policy='tf32x3'))

    def save_sample(key, label, seconds, *, position=None, purpose='retest', started_at=0):
        run.state['jobs'][f'{key}/{label}'] = [dict(
            status='timeout' if seconds is None else 'passed', task='tp', kind='bench',
            candidate=key, purpose=purpose, pair_id=label, position=position, started_at=started_at,
            report=f'{key}/{label}.json', timing=_bench(sup.BASELINE, seconds)['timing'] if seconds else {})]

    for key, value in ((a, 1.004), (b, 1.)):
        run.state['jobs'][key + '/accuracy'] = [dict(
            status='passed', task='tp', kind='accuracy', candidate=key, purpose='initial',
            variant='standard', max_normalized_error=.5, report=f'{key}/accuracy.json')]
        save_sample(key, 'initial', [value] * 3, purpose='initial')
    save_sample(a, 'screen-ab', None, position='left', started_at=1)
    save_sample(b, 'screen-ab', [1.030], position='right', started_at=2)
    save_sample(b, 'screen-ba', [.990], position='left', started_at=3)
    save_sample(a, 'screen-ba', [1.010], position='right', started_at=4)
    save_sample(a, 'supplement-ab', [1.020], position='left', started_at=5)

    rows = run.ranking('tp', retest=True)
    assert [row['candidate'] for row in rows] == [b, a]
    assert rows[1]['retest_attempts'][0]['status'] == 'timeout'
    assert all(row['retest_status'] == 'incomplete' and 'tie_break' not in row for row in rows)

    save_sample(b, 'supplement-ab', [1.030], position='right', started_at=6)
    save_sample(b, 'supplement-ba', [.990], position='left', started_at=7)
    save_sample(a, 'supplement-ba', [1.010], position='right', started_at=8)
    rows = run.ranking('tp', retest=True)
    assert [row['candidate'] for row in rows] == [a, b]
    assert all(row['retest_status'] == 'completed' and 'tie_break' in row for row in rows)


@linux_only
def test_child_exit_before_cutoff_does_not_accept_late_validation(tmp_path):
    clock = [10_000.]
    run = _new(tmp_path, lambda: clock[0])
    clock[0] = run.state['deadline'] - 20

    def validate(directory, returncode, timed_out):
        assert returncode == 0 and not timed_out
        clock[0] = run.state['deadline'] + 1
        return {'status': 'passed', 'timing': {'max_rank_seconds': [1.]}}

    result = run.run_job('final/bench', 'final', [sys.executable, '-c', 'pass'], run.state['deadline'],
                         validate=validate)
    assert result['status'] == 'timeout'
    assert 'timing' not in result and 'accepted_at' not in result


def _final_evidence(run, monkeypatch):
    path = run.root / 'final-attempts' / 'attempt-01' / 'wzhgjz.py'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'# frozen')
    digest = sup.sha256(path)
    manifest = path.with_suffix('.manifest.json')
    sup.atomic_json(manifest, {'settings': sup.BASELINE.manifest_settings(), 'sha256': digest})
    manifest_sha = sup.sha256(manifest)
    run.data.mkdir()
    run.inputs.mkdir()
    selected, accuracy, bench = {}, {}, {}
    for task in sup.TASKS:
        selected[task] = run.candidate(task, sup.BASELINE)
        name = f'{task}-input.npz'
        source = run.data / name
        np.savez(source, x=np.ones(1, dtype=np.float32))
        monkeypatch.setitem(sup.NPZ_FILES, task, (name, source.stat().st_size, sup.sha256(source)))
        (run.inputs / name).symlink_to(source)
        output = run.root / f'official-{task}.npz'
        np.savez(output, out=np.ones(1, dtype=np.float32))
        output_digest = sup.sha256(output)
        report = _accuracy(task, digest, sweep=task == 'pp')
        report['official_output'] = {'file': output.name, 'sha256': output_digest}
        a_path, b_path = (run.root / f'{task}-{phase}.json' for phase in ('accuracy', 'bench'))
        sup.atomic_json(a_path, report)
        measured = _bench(sup.BASELINE, [1.1], task=task, digest=digest,
                          accuracy={'file': str(a_path.resolve()), 'sha256': sup.sha256(a_path)})
        sup.atomic_json(b_path, measured)
        common = {'accepted_at': run.wall(), 'submission_sha256': digest, 'manifest_sha256': manifest_sha,
                  'data_sha256': sup.NPZ_FILES[task][2]}
        accuracy[task] = dict(common, report=run.rel(a_path), report_sha256=sup.sha256(a_path),
                              output=run.rel(output), output_sha256=output_digest, stress_gate='passed')
        bench[task] = dict(common, report=run.rel(b_path), report_sha256=sup.sha256(b_path),
                           timing=measured['timing'], repeats=1)
    run.state['input_identity'] = sup._asset_identity(run.data)
    return 'attempt-01', selected, 1, accuracy, bench


@linux_only
def test_final_acceptance_clock_includes_full_evidence_hashing(tmp_path, monkeypatch):
    clock = [10_000.]
    run = _new(tmp_path, lambda: clock[0])
    args = _final_evidence(run, monkeypatch)
    sha256 = sup.sha256

    def hash_last(path):
        digest = sha256(path)
        if path == run.inputs / sup.NPZ_FILES['pp'][0]:
            clock[0] = run.state['deadline'] + .1
        return digest

    monkeypatch.setattr(sup, 'sha256', hash_last)
    with pytest.raises(ValueError, match='validation completed after the deadline'):
        run._accept_final(*args)
    assert not (run.root / 'final').exists()


@linux_only
@pytest.mark.parametrize('damage', [None, 'output', 'accuracy', 'bench', 'input', 'source', 'manifest', 'acceptance'])
def test_recovery_publishes_only_unchanged_predeadline_evidence(tmp_path, monkeypatch, damage):
    clock = [10_000.]
    run = _new(tmp_path, lambda: clock[0])
    proof = run._accept_final(*_final_evidence(run, monkeypatch))
    assert proof['accepted_at'] == clock[0]
    if damage == 'acceptance':
        del proof['accepted_at']
    elif damage is not None:
        tp = proof['tasks']['tp']
        relatives = {'output': tp['output'], 'accuracy': tp['accuracy'], 'bench': tp['bench'],
                     'input': run.rel(run.inputs / sup.NPZ_FILES['tp'][0]), 'source': proof['source'],
                     'manifest': str(Path(proof['source']).with_suffix('.manifest.json'))}
        changed = run.root / relatives[damage]
        data = changed.read_bytes()
        before = changed.stat()
        changed.write_bytes(data[:-1] + (b' ' if damage in ('accuracy', 'bench', 'manifest') else bytes([data[-1] ^ 1])))
        if damage == 'input':
            os.utime(changed, ns=(before.st_atime_ns, before.st_mtime_ns))
    run.state['final'] = proof
    run.save()
    clock[0] = run.state['deadline'] + 5
    resumed = _new(tmp_path, lambda: clock[0])
    assert resumed.run() == int(damage is not None)
    published = resumed.root / proof['file']
    if damage is None:
        assert resumed.state['status'] == 'passed' and sup.sha256(published) == proof['sha256']
    else:
        assert resumed.state['status'] == 'unaccepted' and not published.exists()
