"""Search frozen submission policies using both public two-rank entrypoints."""

import argparse
import json
import math
import os
import statistics
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from ..assets import BENCH, NPZ_FILES, PP_NAMES, TP_NAMES, StoredArrays, atomic_json, environment, official_arrays, sha256
from ..export import export_submission
from ..tests.reference_models import result_arrays
from .diagnostics import _fp32_isclose
from .evaluate import TINY, _inputs, _load_submission, _worker_workload
from .precision import POLICIES

_TASKS = ('tp', 'pp')
# The last FFN has a 513-element reduction per TP rank; tails and PP batch
# remainders exercise different numerical paths than aligned official shapes.
_CASES = {
    'balanced': TINY,
    'outliers': {'tp': dict(B=2, T=9, d_model=64, d_ff=258, n_heads=16), 'pp': dict(B=13, D=47)},
    'cancellation': {'tp': dict(B=2, T=7, d_model=64, d_ff=1026, n_heads=16), 'pp': dict(B=9, D=65)},
}
_TOL = 1e-3
ALIGNED_TIMING = 'aligned_abi_checked_warmup_v1'


def _search_inputs(task, profile, seed, *, batch=None):
    import torch

    generator = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32)

    c = _CASES[profile][task]
    if task == 'tp':
        d, f = c['d_model'], c['d_ff']
        data = {'x': rand(c['B'], c['T'], d)}
        for name in TP_NAMES:
            if name.startswith('ln'):
                data[name] = rand(d).mul_(0.1)
                if name.endswith('weight'):
                    data[name].add_(1.)
            else:
                shape = (f, d) if name == 'ffn.fc1.weight' else (d, f) if name == 'ffn.fc2.weight' else (d, d)
                data[name] = rand(*shape).mul_(1 / math.sqrt(shape[1]))
    else:
        d = c['D']
        data = {'x': rand(c['B'] if batch is None else batch, d)}
        for name in PP_NAMES:
            w = data[name] = rand(d, d).mul_(1 / math.sqrt(d))
            w.diagonal().add_(0.6)
    if profile == 'outliers':
        data['x'].reshape(-1)[::101].mul_(32.)
        first = 'ffn.fc1.weight' if task == 'tp' else PP_NAMES[0]
        data[first].reshape(-1)[::127].mul_(16.)
    elif profile == 'cancellation':
        # Paired activations with nearly opposite weights make half the first
        # projection's rows cancel, leaving the other half at normal scale.
        n = d // 2 * 2
        x = data['x']
        x[..., 1:n:2] = x[..., :n:2]
        if task == 'tp':
            for name in ('ln1.weight', 'ln1.bias'):
                data[name][1:n:2] = data[name][:n:2]
        w = data['attn.q_proj.weight' if task == 'tp' else PP_NAMES[0]]
        w[::2, 1:n:2] = (-1. + 2. ** -14) * w[::2, :n:2]
        if d % 2:
            w[::2, -1] = 0.
    return data


def _search_cases(seeds, official):
    cases = [(f'{profile}-{seed}', profile, seed) for seed in seeds for profile in _CASES]
    if official:
        cases.append(('official', 'official', None))
    return cases


def _search_accuracy_rank(rank, module_path, backend, cases, members, scratch, tasks=_TASKS):
    import torch

    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    os.environ.update(A3_PARALLEL_BACKEND=backend, A3_CHECK_FINITE='1')
    module = _load_submission(module_path)
    with module.parallel_group(rank, 2, backend):
        for label, profile, seed, *sweep in cases:
            for task in tasks:
                if sweep:
                    batch, microbatches = sweep
                else:
                    batch, microbatches = None, 4
                data = (_inputs(*members[task], task) if profile == 'official'
                        else _search_inputs(task, profile, seed, batch=batch))
                path = Path(scratch) / f'{label}-{task}.npz'
                _worker_workload(module, rank, task, data, None, microbatches, path, backend, 1)
                del data


def _search_bench_rank(rank, module_path, backend, shapes, run, repeats, tasks=_TASKS):
    import torch

    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    os.environ['A3_PARALLEL_BACKEND'] = backend
    module = _load_submission(module_path)
    configs, batches = (BENCH, 1024) if shapes == 'official' else (TINY, 4)
    timings = {}
    with module.parallel_group(rank, 2, backend):
        for task in tasks:
            # Check intermediates on the same config/seed in the warmup. Keep
            # diagnostic scans out of the measured calls. All calls construct
            # fresh operands via the public ABI, not pre-packed kernel inputs.
            os.environ['A3_CHECK_FINITE'] = '1'
            args = (module, rank, task, None, configs[task], batches, None, backend)
            cold = _worker_workload(*args, 1, align=True)
            os.environ['A3_CHECK_FINITE'] = '0'
            timings[task] = {**_worker_workload(*args, repeats, align=True),
                             'checked_warmup_seconds': cold['seconds'][0],
                             'checked_warmup_peak_bytes': cold['cuda_peak_bytes']}
    atomic_json(Path(run) / f'rank-{rank}.json', timings)


def _search_metric(actual, reference):
    """Elementwise, asymmetric FP32 allclose; also require finite results."""
    count = 0
    a, b = actual.reshape(-1), reference.reshape(-1)
    chunk = 1 << 20
    for pos in range(0, a.size, chunk):
        x, y = a[pos:pos + chunk], b[pos:pos + chunk]
        ok = _fp32_isclose(x, y, _TOL, _TOL)
        ok &= np.isfinite(x) & np.isfinite(y)
        count += ok.size - int(np.count_nonzero(ok))
    return {'outside': count, 'elements': a.size}


def _search_check(scratch, expected, metric=_search_metric):
    report = {}
    for (label, task), reference in expected.items():
        names = TP_NAMES if task == 'tp' else PP_NAMES
        keys = ('out', *(name + '_grad' for name in names))
        shapes = {k: reference.members[k][1] if isinstance(reference, StoredArrays) else reference[k].shape for k in keys}
        actual = StoredArrays(Path(scratch) / f'{label}-{task}.npz', shapes)
        report.setdefault(label, {})[task] = {k: metric(actual[k], reference[k]) for k in keys}
    return report


def _search_timing(run, tasks=_TASKS, *, repeats):
    ranks = [json.loads((run / f'rank-{i}.json').read_text(encoding='utf-8')) for i in range(2)]
    result = {}
    for task in tasks:
        measurements = [r.get(task) if isinstance(r, dict) else None for r in ranks]
        samples = [m.get('seconds') if isinstance(m, dict) else None for m in measurements]
        if (repeats < 1 or any(not isinstance(times, list) or len(times) != repeats
                or any(type(s) not in (int, float) or not math.isfinite(s) or s <= 0 for s in times)
                for times in samples)):
            raise ValueError(f'{task}: incomplete or invalid rank timings')
        slowest = list(map(max, zip(*samples, strict=True)))
        result[task] = {'per_rank': measurements, 'max_rank_seconds': slowest,
                        'median_seconds': statistics.median(slowest), 'stdev_seconds': statistics.pstdev(slowest)}
    score = sum(m['median_seconds'] for m in result.values())
    if not math.isfinite(score):
        raise ValueError('Combined benchmark timing must be finite')
    return result, score


def search(*, policies, seeds, run, backend='nccl', shapes='tiny', data=None, repeats=3):
    from .workers import spawn_parallel
    from torch.multiprocessing.spawn import ProcessExitedException, ProcessRaisedException

    if 'RANK' in os.environ:
        raise ValueError('Launch precision_search once with python -m; it spawns both ranks for each frozen candidate')
    if not policies or len(set(policies)) != len(policies):
        raise ValueError('Provide a nonempty list of distinct policies')
    if len(set(seeds)) < 2 or len(set(seeds)) != len(seeds) or any(not 0 <= s < 2 ** 63 for s in seeds):
        raise ValueError('At least two distinct nonnegative 63-bit seeds are required')
    if repeats < 1 or shapes not in ('tiny', 'official') or backend not in ('gloo', 'nccl'):
        raise ValueError('Invalid repeat count, shapes, or backend')
    if shapes == 'official' and backend != 'nccl':
        raise ValueError('Official efficiency shapes require two allocated A100s; use tiny for CPU diagnostics')
    devices = None
    if backend == 'nccl':
        from ..gpu_ready import require_allocated_a100

        devices = require_allocated_a100()
    data = Path(data) if data is not None else Path(__file__).resolve().parents[1] / 'data'
    archives = {t: official_arrays(data, t) for t in _TASKS} if shapes == 'official' else {}
    members = {task: (str(a.path.resolve()), a.members) for task, a in archives.items()}
    cases = _search_cases(seeds, bool(archives))
    expected = {}
    for label, profile, seed in cases:
        for task in _TASKS:
            if profile == 'official':
                expected[label, task] = archives[task]
            else:
                strict, _ = result_arrays(task, _search_inputs(task, profile, seed))
                expected[label, task] = {key: t.numpy() for key, t in strict.items()}
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=False)
    report = {'backend': backend, 'devices': devices, 'environment': environment(), 'shapes': shapes,
              'scope': 'CPU/Gloo diagnostic only; not an A100 ranking' if backend == 'gloo' else 'allocated A100 pair',
              'seeds': list(seeds), 'synthetic_shapes': _CASES, 'reference': 'CPU float64 autograd rounded to FP32; verified archive for official inputs',
              'official_archive_sha256': {task: NPZ_FILES[task][2] for task in archives},
              'timed_configs': BENCH if shapes == 'official' else TINY, 'timed_pp_microbatches': 1024 if shapes == 'official' else 4,
              'timing_protocol': ALIGNED_TIMING,
              'timed_initialization_seeds_by_rank': [0, 2026], 'repeats': repeats, 'atol': _TOL, 'rtol': _TOL,
              'score': 'sum of TP and PP medians of per-call slowest rank wall seconds; one checked warmup per task',
              'candidates': [], 'winner': None}
    for index, policy in enumerate(policies):
        directory = run / f'candidate-{index:03d}'
        candidate = {'policy': policy, 'passed': False, 'official_status': 'not_run'}
        report['candidates'].append(candidate)
        try:
            path, digest = export_submission(group='precision_search', policy=policy, out=directory / 'submission.py')
            candidate.update(file=str(path.relative_to(run)), sha256=digest)
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                spawn_parallel(_search_accuracy_rank, args=(str(path), backend, cases, members, scratch))
                checks = candidate['accuracy'] = _search_check(scratch, expected)
            if archives:
                candidate['official_status'] = ('failed' if any(
                    m['outside'] for task in checks['official'].values() for m in task.values()) else 'passed')
            if any(m['outside'] for case in checks.values() for task in case.values() for m in task.values()):
                candidate['error'] = 'Accuracy gate failed'
            else:
                spawn_parallel(_search_bench_rank, args=(str(path), backend, shapes, str(directory), repeats))
                if sha256(path) != digest:
                    raise ValueError('Submission changed during the search')
                candidate['timing'], candidate['seconds'] = _search_timing(directory, repeats=repeats)
                candidate['passed'] = True
        except (ProcessExitedException, ProcessRaisedException, ValueError, FileNotFoundError, zipfile.BadZipFile) as exc:
            candidate['error'] = str(exc)
        atomic_json(run / 'search.json', report)
    best = min((c for c in report['candidates'] if c['passed']), key=lambda c: c['seconds'], default=None)
    if best is not None:
        report['winner'] = {key: best[key] for key in ('policy', 'seconds', 'file', 'sha256')}
    atomic_json(run / 'search.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policies', help='Comma-separated frozen names or forward:dx:dw routes (default: available named policies)')
    parser.add_argument('--seeds', type=int, nargs='+', default=[337, 719], help='At least two distinct off-official seeds')
    parser.add_argument('--shapes', choices=('tiny', 'official'), default='tiny', help='Official adds archive checks and uses full efficiency workloads')
    parser.add_argument('--backend', choices=('gloo', 'nccl'), default='nccl')
    parser.add_argument('--data', type=Path, help='Directory containing the verified official NPZ archives')
    parser.add_argument('--run', required=True, type=Path, help='New directory for frozen files, per-rank timing and search.json')
    parser.add_argument('--repeats', type=int, default=3, help='Measured calls per task, after one checked warmup')
    args = parser.parse_args()
    if args.policies is not None:
        args.policies = [p.strip() for p in args.policies.split(',')]
    else:
        args.policies = [p for p in POLICIES if args.backend == 'nccl' or p == 'ieee' or p.startswith(('int8_slicing', 'ozaki2_'))]
    report = search(**vars(args))
    print(json.dumps({'report': str(args.run / 'search.json'), 'scope': report['scope'], 'winner': report['winner']}))
    return 0 if report['winner'] is not None else 1


if __name__ == '__main__':
    raise SystemExit(main())
