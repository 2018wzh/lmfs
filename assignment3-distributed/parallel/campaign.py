"""Qualify or time one frozen TP/PP entrypoint on an allocated A100 pair."""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import zipfile
from functools import partial
from pathlib import Path

import numpy as np

from ..assets import BENCH, NPZ_FILES, PP_NAMES, TP_NAMES, atomic_json, environment, official_arrays, sha256
from ..tests.reference_models import result_arrays
from .diagnostics import compare_arrays
from .evaluate import TINY, _load_submission, frozen_settings
from .precision_search import (ALIGNED_TIMING, _CASES, _TOL, _search_accuracy_rank, _search_bench_rank,
                               _search_cases, _search_check, _search_inputs, _search_timing)

SEEDS = (337, 719)
PP_SWEEP = (1, 2, 4, 8, 16)
CLAIM_FIELDS = ('task', 'shapes', 'backend', 'data_sha256')
METRIC = partial(compare_arrays, atol=_TOL, rtol=_TOL, diagnostic_rtol=1e-5)
ACCURACY_RULE = 'fp32_isclose_ieee_gross_v1'
GROSS_RTOL = 1e-5


def _read_report(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    report = json.loads(data)
    if not isinstance(report, dict):
        raise ValueError('Expected a campaign report object')
    return report, {'file': str(path), 'sha256': hashlib.sha256(data).hexdigest()}


def _bench_protocol(task, shapes):
    config = (BENCH if shapes == 'official' else TINY)[task]
    microbatches = (1024 if shapes == 'official' else 4) if task == 'pp' else None
    return {'config': config, 'seed_by_rank': [0, 2026], 'microbatches': microbatches,
            'effective_microbatches': min(config['B'], microbatches) if microbatches else None,
            'timing_protocol': ALIGNED_TIMING}


def _require_accuracy(path, report):
    try:
        record, evidence = _read_report(path)
        if any(key not in report or record.get(key) != report[key]
               for key in (*CLAIM_FIELDS, 'submission_sha256', 'frozen_settings')):
            raise ValueError('accuracy and benchmark identities differ')
        _check_accuracy(record)
    except (OSError, ValueError) as exc:
        raise ValueError(f'Bench requires a passed accuracy report for this task, module SHA, data SHA and protocol: {exc}') from exc
    return evidence


def _nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _finite(metric):
    return isinstance(metric, dict) and all(
        type(metric.get(key)) is int and metric[key] == 0 for key in ('nonfinite', 'reference_nonfinite')
    )


def _valid_metric(metric):
    return (_finite(metric) and type(metric.get('count')) is int and metric['count'] > 0
            and metric.get('atol') == _TOL and metric.get('rtol') == _TOL
            and all(_nonnegative(metric.get(key)) for key in ('max_abs', 'max_normalized_error', 'fraction_outside'))
            and metric['fraction_outside'] <= 1
            and type(metric.get('reference_is_zero')) is bool and 'relative_l2' in metric
            and (_nonnegative(metric['relative_l2']) if not metric['reference_is_zero']
                 else metric['relative_l2'] is None
                 or (_nonnegative(metric['relative_l2']) and metric['relative_l2'] == 0 == metric['max_abs'])))


def _passes(metric):
    return _valid_metric(metric) and metric['fraction_outside'] == 0


def _within_gross_limit(metric):
    return _valid_metric(metric) and (metric['max_abs'] <= float(np.float32(metric['atol']))
                                     if metric['reference_is_zero'] else metric['relative_l2'] <= GROSS_RTOL)


def _stress_gate(checks, ieee=None, *, calibrate=False):
    exceeded = False
    for case, tensors in checks.items():
        for name, metric in tensors.items():
            if calibrate and not _within_gross_limit(metric):
                return 'failed'
            if _passes(metric):
                continue
            if not _within_gross_limit(metric):
                return 'failed'
            if not calibrate:
                baseline = (ieee or {}).get(case, {}).get(name)
                if (not _within_gross_limit(baseline)
                        or metric['fraction_outside'] > baseline['fraction_outside']
                        or metric['max_normalized_error'] > baseline['max_normalized_error']):
                    return 'failed'
            exceeded = True
    return ('calibration' if calibrate else 'ieee_relative') if exceeded else 'passed'


def _ieee_baseline(report):
    flags = report.get('frozen_settings')
    if not isinstance(flags, dict) or any(flags.get(key) is not False for key in ('gelu_epilogue', 'dgelu_layout', 'graph')):
        return False
    if report['task'] == 'pp':
        return (flags.get('pp_policy') == 'ieee' and flags.get('pp_schedule') == '1f1b'
                and flags.get('pp_dw_group', 1) == 1 and not flags.get('pp_dw_ordered', False))
    return (flags.get('policy') == 'ieee' and flags.get('row_chunks') == 1 and flags.get('row_backend') == 'nccl'
            and flags.get('overlap') is False and flags.get('row_overlap') is False
            and not flags.get('tp_pack_qkv', False) and not flags.get('tp_sum_ffn_backward', False))


def _sweep_spec():
    return {'B': 33, 'D': 65, 'microbatches': list(PP_SWEEP)}


def _case_plan(*, official, sweep):
    official_cases = [('official', 'official', None)] if official else []
    stress = _search_cases(SEEDS, False)
    if sweep:
        stress.extend((f'sweep-{n}', 'cancellation', SEEDS[0], 33, n) for n in PP_SWEEP)
    return official_cases, stress


def _calibration(path, report, *, sweep=False):
    if path is None:
        return None, None
    ieee, evidence = _read_report(path)
    if (ieee.get('task') != report['task'] or not _ieee_baseline(ieee)
            or any(ieee.get(key) != report[key] for key in CLAIM_FIELDS)):
        raise ValueError('IEEE calibration must use the same task, protocol, archive and seeds')
    _check_accuracy(ieee, sweep=True if sweep else None)
    module = ieee.get('module')
    if not isinstance(module, str) or sha256(module) != ieee['submission_sha256']:
        raise ValueError('IEEE calibration submission changed')
    return ieee['accuracy'], evidence


def _check_accuracy(report, *, sweep=None):
    task, shapes = report.get('task'), report.get('shapes')
    declared_sweep = report.get('pp_sweep')
    official = shapes == 'official'
    digest = report.get('submission_sha256')
    if (task not in ('tp', 'pp') or shapes not in ('tiny', 'official')
            or report.get('backend') not in (('nccl',) if official else ('gloo', 'nccl'))
            or 'data_sha256' not in report or report['data_sha256'] != (NPZ_FILES[task][2] if official else None)
            or not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest)
            or not isinstance(report.get('frozen_settings'), dict)
            or report.get('phase') != 'accuracy' or report.get('status') != 'passed'
            or report.get('accuracy_rule') != ACCURACY_RULE or report.get('seeds') != list(SEEDS)
            or report.get('synthetic_shapes') != {k: v[task] for k, v in _CASES.items()}
            or 'pp_sweep' not in report
            or 'ieee_reference' not in report
            or (declared_sweep is not None and (task != 'pp' or declared_sweep != _sweep_spec()))
            or (sweep is not None and sweep != (declared_sweep is not None))
            or report.get('official_status') != ('passed' if official else 'not_run')
            or 'official_passed' not in report or report['official_passed'] is not (True if official else None)):
        raise ValueError('accuracy report lacks the required protocol, seeds, or sweep')
    official_cases, stress_cases = _case_plan(official=official, sweep=declared_sweep is not None)
    checks = report.get('accuracy')
    names = TP_NAMES if task == 'tp' else PP_NAMES
    keys = {'out', *(name + '_grad' for name in names)}
    if (not isinstance(checks, dict) or set(checks) != {case[0] for case in official_cases + stress_cases}
            or any(not isinstance(tensors, dict) or tensors.keys() != keys
                   or not all(map(_valid_metric, tensors.values())) for tensors in checks.values())):
        raise ValueError('accuracy report lacks complete per-case tensor evidence')
    if official and not all(map(_passes, checks['official'].values())):
        raise ValueError('official proxy failed')
    ieee = _ieee_baseline(report)
    reference = report.get('ieee_reference')
    baseline = None
    if reference is not None:
        if (ieee or not isinstance(reference, dict) or not isinstance(reference.get('file'), str)):
            raise ValueError('invalid IEEE calibration identity')
        baseline, evidence = _calibration(reference['file'], report, sweep=declared_sweep is not None)
        if reference != evidence:
            raise ValueError('IEEE calibration report changed')
    gate = _stress_gate({case[0]: checks[case[0]] for case in stress_cases}, baseline, calibrate=ieee)
    if gate == 'failed' or report.get('stress_gate') != gate:
        raise ValueError('stress evidence does not meet the declared gate')


def _expected(task, cases, archive):
    result = {}
    sweep_reference = None
    for label, profile, seed, *sweep in cases:
        if profile == 'official':
            result[label, task] = archive
        else:
            batch = sweep[0] if sweep else None
            ref = sweep_reference if sweep else None
            if ref is None:
                strict, _ = result_arrays(task, _search_inputs(task, profile, seed, batch=batch))
                ref = {key: value.numpy() for key, value in strict.items()}
                if sweep:
                    sweep_reference = ref
            result[label, task] = ref
    return result


def _run_accuracy(spawn_parallel, args, report, archive):
    if args.ieee_reference is not None and _ieee_baseline(report):
        raise ValueError('the IEEE baseline must qualify without another calibration report')
    baseline, ieee_evidence = _calibration(args.ieee_reference, report, sweep=args.pp_sweep)
    task = args.task
    archive_cases, stress_cases = _case_plan(official=archive is not None, sweep=args.pp_sweep)
    members = {task: (str(archive.path.resolve()), archive.members)} if archive is not None else {}
    report.update(seeds=list(SEEDS), synthetic_shapes={k: v[task] for k, v in _CASES.items()},
                  pp_sweep=_sweep_spec() if args.pp_sweep else None,
                  reference='verified official archive; synthetic CPU FP64 autograd rounded to FP32',
                  ieee_reference=ieee_evidence, accuracy_rule=ACCURACY_RULE,
                  official_status='not_run', official_passed=None, accuracy={}, accuracy_seconds={})
    # Commit the official evidence before running artificial stress cases. A
    # failed or interrupted stress run cannot be mistaken for qualification.
    for cases, group in ((archive_cases, 'official'), (stress_cases, 'stress')):
        if not cases:
            continue
        before = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=f'{group}-', dir=args.run) as scratch:
            expected = _expected(task, cases, archive)
            spawn_parallel(_search_accuracy_rank,
                           args=(str(args.module), args.backend, cases, members, scratch, (task,)))
            scan = time.monotonic()
            values = _search_check(scratch, expected, METRIC)
            report['accuracy'].update({case: items[task] for case, items in values.items()})
            report['accuracy_seconds'][group] = {'workload_and_write': scan - before, 'scan': time.monotonic() - scan}
            if group == 'official':
                report['official_passed'] = all(map(_passes, report['accuracy']['official'].values()))
                report['official_status'] = 'passed' if report['official_passed'] else 'failed'
                if args.keep_official_output and report['official_passed']:
                    name = f'official-{task}.npz'
                    target = args.run / name
                    (Path(scratch) / name).replace(target)
                    report['official_output'] = {'file': name, 'sha256': sha256(target)}
                atomic_json(args.run / 'report.json', report)
    report['stress_gate'] = _stress_gate(
        {k: v for k, v in report['accuracy'].items() if k != 'official'}, baseline,
        calibrate=baseline is None and _ieee_baseline(report))
    return 'passed' if report['official_passed'] is not False and report['stress_gate'] != 'failed' else 'accuracy_failed'


def run_campaign(args):
    import torch
    from .workers import spawn_parallel
    from torch.multiprocessing.spawn import ProcessExitedException, ProcessRaisedException

    if 'RANK' in os.environ:
        raise ValueError('Launch one parent without torchrun; campaign spawns both ranks')
    if args.repeats < 1 or args.shapes == 'official' and args.backend != 'nccl':
        raise ValueError('Positive repeats required; official shapes require NCCL')
    if args.phase == 'bench' and not args.accuracy:
        raise ValueError('Bench requires --accuracy PATH from the same frozen file')
    if (args.phase == 'accuracy' and args.accuracy) or (args.phase == 'bench' and (
            args.ieee_reference or args.pp_sweep or args.keep_official_output)):
        raise ValueError('Accuracy and benchmark options cannot be mixed')
    if args.pp_sweep and args.task != 'pp':
        raise ValueError('--pp-sweep requires --task pp')

    args.module, args.run = args.module.resolve(), args.run.resolve()
    args.run.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {'task': args.task, 'phase': args.phase, 'backend': args.backend, 'shapes': args.shapes,
              'module': str(args.module), 'status': 'running', 'repeats': args.repeats,
              'threshold_source': 'proxy; official scorer not applied', 'atol': _TOL, 'rtol': _TOL,
              'diagnostic_rtol': 1e-5}
    try:
        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
        report['submission_sha256'] = sha256(args.module)
        report['frozen_settings'] = frozen_settings(_load_submission(str(args.module)))
        report['environment'] = environment()
        if args.backend == 'nccl':
            from ..gpu_ready import require_allocated_a100

            report['devices'] = require_allocated_a100()
        archive = official_arrays(args.data, args.task) if args.shapes == 'official' else None
        report['data_sha256'] = NPZ_FILES[args.task][2] if archive is not None else None
        if args.phase == 'accuracy':
            report['status'] = _run_accuracy(spawn_parallel, args, report, archive)
        else:
            report['accuracy_report'] = _require_accuracy(args.accuracy, report)
            report.update(_bench_protocol(args.task, args.shapes),
                          timing_scope='complete ABI call, synchronized; one checked warmup, not pure cold latency')
            spawn_parallel(_search_bench_rank, args=(str(args.module), args.backend, args.shapes, str(args.run),
                                                    args.repeats, (args.task,)))
            timing, _ = _search_timing(args.run, (args.task,), repeats=args.repeats)
            report['timing'] = timing[args.task]
            report['status'] = 'passed'
        if sha256(args.module) != report['submission_sha256']:
            report.pop('timing', None)
            raise ValueError('Submission changed during the campaign')
    except (OSError, ValueError, ImportError, SyntaxError, RuntimeError, FloatingPointError, zipfile.BadZipFile,
            ProcessExitedException, ProcessRaisedException) as exc:
        report['error'] = str(exc)
        lower = str(exc).lower()
        report['status'] = ('oom' if 'out of memory' in lower else
                            'accuracy_failed' if 'nonfinite output or gradient' in lower else 'error')
        print(exc, file=sys.stderr)
    report['elapsed_seconds'] = time.monotonic() - started
    atomic_json(args.run / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('tp', 'pp'), required=True)
    parser.add_argument('--module', type=Path, required=True)
    parser.add_argument('--phase', choices=('accuracy', 'bench'), required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--backend', choices=('nccl', 'gloo'), default='nccl')
    parser.add_argument('--shapes', choices=('official', 'tiny'), default='official')
    parser.add_argument('--accuracy', type=Path, help='pass record for benchmark eligibility')
    parser.add_argument('--ieee-reference', type=Path, help='same-task IEEE accuracy report for stress calibration')
    parser.add_argument('--pp-sweep', action='store_true', help='validate B=33, D=65 with 1, 2, 4, 8 and 16 microbatches')
    parser.add_argument('--keep-official-output', action='store_true', help='retain the official output NPZ for final review')
    args = parser.parse_args()
    try:
        report = run_campaign(args)
    except ValueError as exc:
        parser.error(str(exc))
    print(args.run / 'report.json')
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
