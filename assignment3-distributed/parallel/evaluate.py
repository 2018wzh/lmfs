import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

from ..assets import ACCURACY, BENCH, NPZ_FILES, PP_NAMES, TP_NAMES, StoredArrays, atomic_json, environment, official_arrays, sha256
from .diagnostics import compare_arrays

TINY = {'tp': {'B': 2, 'T': 5, 'd_model': 32, 'd_ff': 40, 'n_heads': 16}, 'pp': {'B': 5, 'D': 7}}


def _load_submission(path):
    if path is None:
        from . import workers

        return workers
    spec = importlib.util.spec_from_file_location('_a3_evaluated_submission', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tiny(task):
    import torch

    rng = torch.Generator().manual_seed(2026)
    if task == 'tp':
        shapes = dict(zip(TP_NAMES, [(32,)] * 4 + [(32, 32)] * 4 + [(40, 32), (32, 40)], strict=True))
        shapes['x'] = (2, 5, 32)
    else:
        shapes = dict.fromkeys(PP_NAMES, (7, 7))
        shapes['x'] = (5, 7)
    return {k: torch.randn(shape, generator=rng, dtype=torch.float32).mul_(0.3) for k, shape in shapes.items()}


def _inputs(path, members, task):
    import numpy as np
    import torch

    names = TP_NAMES if task == 'tp' else PP_NAMES
    # Private copy-on-write views give torch writable metadata with no heap copy
    # and no permission to edit the official archive.
    def tensor(key):
        offset, shape = members[key]
        return torch.from_numpy(np.memmap(path, mode='c', offset=offset, shape=shape, dtype='<f4'))

    return {k: tensor(k) for k in ('x', *names)}


def _worker_workload(module, rank, task, data, config, microbatches, result_path, backend, repeats, *, align=False):
    """Time complete submission entrypoints, including any operand preparation."""
    import torch
    import torch.distributed as dist

    if result_path is None:
        os.environ.pop('TPPP_RESULT_PATH', None)
    else:
        os.environ['TPPP_RESULT_PATH'] = str(result_path)
    call = module.tensor_parallelism_main if task == 'tp' else module.pipeline_parallelism_main
    kwargs = dict(rank=rank, world_size=2, input=data, config=config)
    if task == 'pp':
        kwargs['num_micro_batches'] = microbatches
    elapsed, memory = [], []
    for _ in range(repeats):
        if align:
            dist.barrier()
            if backend == 'nccl':
                torch.cuda.synchronize()
        if backend == 'nccl':
            torch.cuda.reset_peak_memory_stats()
        before = time.perf_counter()
        call(**kwargs)
        if backend == 'nccl':
            torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - before)
        if backend == 'nccl':
            memory.append({'allocated': torch.cuda.max_memory_allocated(), 'reserved': torch.cuda.max_memory_reserved()})
    return {'seconds': elapsed, 'cuda_peak_bytes': memory}


def _rank_eval(rank, settings):
    import torch

    run = Path(settings['run'])
    backend = settings['backend']
    os.environ['A3_PARALLEL_BACKEND'] = backend
    os.environ['A3_CHECK_FINITE'] = '1'
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    module = _load_submission(settings['module'])
    if backend == 'nccl':
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', rank)))
    report = {}
    for task in settings['tasks']:
        data = config = None
        if settings['mode'] == 'accuracy':
            key = settings['archives'].get(task)
            data = _inputs(*key, task) if key is not None else _tiny(task)
        else:
            config = (BENCH if settings['shapes'] == 'official' else TINY)[task]
        path = run / f'{task}.npz' if data is not None else None
        report[task] = _worker_workload(module, rank, task, data, config, settings['microbatches'], path,
                                        backend, settings['repeats'])
        del data
    atomic_json(run / f'rank-{rank}.json', report)


def _tiny_expected(task):
    from ..tests.reference_models import result_arrays

    expected, _ = result_arrays(task, _tiny(task))
    return {k: t.numpy() for k, t in expected.items()}


def _summarize(settings, archives):
    run = Path(settings['run'])
    ranks = [json.loads((run / f'rank-{i}.json').read_text(encoding='utf-8')) for i in range(2)]
    report = {k: v for k, v in settings.items() if k != 'archives'}
    report['submission_sha256'] = sha256(settings['module']) if settings['module'] is not None else None
    if settings['module'] is None:
        from . import kernels as module
    else:
        module = _load_submission(settings['module'])
    flags = ('POLICY', 'ROW_CHUNKS', 'OVERLAP', 'PP_SCHEDULE', 'GELU_EPILOGUE', 'DGELU_LAYOUT', 'ROW_BACKEND', 'GRAPH')
    report['frozen_settings'] = {key.lower(): getattr(module, 'FROZEN_' + key, None) for key in flags}
    report['environment'] = environment()
    report['policy'] = report['frozen_settings']['policy']
    if settings['backend'] == 'gloo':
        atoms = (report['policy'] or '').split(':')
        integer = any(p.startswith(('int8_slicing', 'ozaki2_')) for p in atoms)
        report['numeric_implementation'] = 'cpu_integer_reference' if integer else 'torch_cpu_fp32'
    else:
        report['numeric_implementation'] = 'triton_sm80_projection_and_tiled_attention'
    report['reference_sha256'] = {task: NPZ_FILES[task][2] for task in archives}
    report['seed_by_rank'] = [0, 2026] if settings['mode'] == 'bench' else None
    report['grading'] = 'diagnostic only; official tolerance and timing unverified — confirm first'
    report['timing'] = {}
    valid = True
    for task in settings['tasks']:
        per_rank = [rank[task] for rank in ranks]
        elapsed = list(map(max, zip(*(x['seconds'] for x in per_rank), strict=True)))
        report['timing'][task] = {
            'cold_seconds': elapsed[0], 'repeated_median_seconds': statistics.median(elapsed[1:]) if len(elapsed) > 1 else None,
            'repeated_stdev_seconds': statistics.pstdev(elapsed[1:]) if len(elapsed) > 1 else None,
            'max_rank_seconds': elapsed, 'per_rank': per_rank,
        }
        if settings['mode'] == 'accuracy':
            names = TP_NAMES if task == 'tp' else PP_NAMES
            expected = archives[task] if task in archives else _tiny_expected(task)
            keys = ('out', *(name + '_grad' for name in names))
            expected_shapes = {k: expected.members[k][1] if task in archives else expected[k].shape for k in keys}
            actual = StoredArrays(run / f'{task}.npz', expected_shapes)
            metrics = {k: compare_arrays(actual[k], expected[k]) for k in keys}
            report.setdefault('accuracy', {})[task] = metrics
            valid &= all(m['fraction_outside'] == 0 for m in metrics.values())
    if settings['mode'] == 'accuracy':
        report['pass_diagnostic_atol1e-3_rtol1e-5'] = valid
    atomic_json(run / 'report.json', report)
    print(run / 'report.json')
    if not valid:
        raise SystemExit('One or more outputs exceed the explicit diagnostic tolerance')


def evaluate_parallel(*, mode, tasks, shapes, data, run, module, backend, repeats=3, microbatches=None):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    tasks = tuple(tasks.split(',')) if isinstance(tasks, str) else tuple(tasks)
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - {'tp', 'pp'}:
        raise ValueError('Tasks must be a unique comma-separated selection of tp,pp')
    if mode == 'bench' and shapes == 'official' and backend != 'nccl':
        raise ValueError('Official efficiency presets require the two assigned CUDA devices')
    if backend == 'nccl':
        from ..gpu_ready import require_allocated_a100

        require_allocated_a100()
    pp_count = 1024 if shapes == 'official' and mode == 'bench' else 4
    if microbatches is not None and (microbatches <= 0 or (shapes == 'official' and microbatches != pp_count)):
        raise ValueError(f'Invalid microbatch count; official {mode} requires {pp_count}')
    if repeats <= 0:
        raise ValueError('Repeats must be positive')
    run = Path(run).resolve()
    rank = int(os.environ.get('RANK', '0'))
    external = 'RANK' in os.environ
    if rank == 0:
        run.mkdir(parents=True, exist_ok=False)
    # torchrun ranks independently validate the official archives before the
    # first collective. Spawn validates once and passes only names/offsets.
    archives = {task: official_arrays(data, task) for task in tasks} if mode == 'accuracy' and shapes == 'official' else {}
    settings = {
        'mode': mode, 'tasks': tasks, 'shapes': shapes, 'run': str(run), 'backend': backend,
        'module': str(Path(module).resolve()) if module else None,
        'microbatches': microbatches or pp_count, 'repeats': repeats if mode == 'bench' else 1,
        'archives': {task: (str(array.path.resolve()), array.members) for task, array in archives.items()},
    }
    if external:
        from .workers import parallel_group

        size = int(os.environ['WORLD_SIZE'])
        with parallel_group(rank, size, backend):
            _rank_eval(rank, settings)
            dist.barrier()
    else:
        mp.spawn(_rank_eval, args=(settings,), nprocs=2)
    if rank == 0:
        _summarize(settings, archives)
