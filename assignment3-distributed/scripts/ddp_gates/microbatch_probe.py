"""Compare D329 update layouts on one assigned pair, without validation or checkpoints."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tarfile
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from a3.assets import atomic_json, sha256
from a3.owt import Corpus, SlotSampler, verify_manifest
from a3.presets import Preset
from a3.scripts.ddp_rescreen import STRICT_PROFILE, Deadline, Supervisor, _device_lock_path, _lock
from a3.train.checkpoint import code_identity

LAYOUTS = ((2, 4), (4, 2), (8, 1))
STEPS, WARMUP, TOKENS = 10, 2, 65_536
BUDGET_SECONDS = 119
ATOL, MIN_GAIN = 1e-3, .05
CONTROL = 'queue/jobs/d329-muon-control/01/config.json'
GPU_UUID = re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')


def load_candidate(evidence, checksum):
    if sha256(evidence) != checksum.read_text(encoding='ascii').split()[0]:
        raise ValueError('Evidence archive SHA-256 mismatch')
    with tarfile.open(evidence) as archive:
        p = Preset(**json.load(archive.extractfile(CONTROL)))
        release = json.load(archive.extractfile('release.json'))
        plan = json.load(archive.extractfile('plan.json'))
        summary = json.load(archive.extractfile('summary.json'))
    if plan['formal'] is not False or summary['runs']['d329-muon-control']['status'] != 'complete':
        raise ValueError('The D329 control did not complete the research screen')
    if (p.name, p.microbatch, p.accum, p.tokens_per_update) != ('d329', 2, 4, TOKENS):
        raise ValueError('Expected the screened D329 MB2×4 baseline')
    return p, plan['seed'], release['identity']


def batch_hashes(count, seq, seed, microbatch, accum):
    ranks = [SlotSampler(count, seq, seed=seed) for _ in range(2)]
    return [hashlib.sha256(json.dumps([
        int(offset) for _ in range(accum) for rank in range(2)
        for offset in ranks[rank].take(rank, 2, microbatch)
    ]).encode()).hexdigest() for _ in range(STEPS)]


def _valid_steps(rows):
    return len(rows) == STEPS and all(
        row['step'] == step and row['tokens'] == step * TOKENS
        and all(math.isfinite(row[key]) for key in ('seconds', 'loss', 'grad_norm', 'lr'))
        and row['seconds'] > 0
        for step, row in enumerate(rows, 1)
    )


def select(results, complete):
    baseline = results.get('2x4')
    recommended = '2x4'
    comparisons = {}
    for mb, accum in LAYOUTS[1:]:
        key = f'{mb}x{accum}'
        challenger = results.get(key)
        if not baseline or not challenger:
            continue
        a, b = baseline['steps'], challenger['steps']
        if not _valid_steps(a) or not _valid_steps(b):
            continue
        metric_delta = {k: max(abs(x[k] - y[k]) for x, y in zip(a, b, strict=True)) for k in ('loss', 'grad_norm')}
        left, right = ([x['seconds'] for x in series[WARMUP:]] for series in (a, b))
        med = statistics.median(right)
        baseline_median = statistics.median(left)
        gain = 1 - med / baseline_median
        wins = sum(y < x for x, y in zip(left, right, strict=True))
        parity = (len(baseline['batch_hashes']) == STEPS
                  and baseline['batch_hashes'] == challenger['batch_hashes']
                  and all(x[k] == y[k] for x, y in zip(a, b, strict=True) for k in ('step', 'lr', 'tokens'))
                  and max(metric_delta.values()) < ATOL)
        comparisons[key] = dict(max_abs_delta=metric_delta, numeric_parity=parity, median_seconds=med,
                                step_time_reduction=gain, faster_steps=wins,
                                eligible=complete and parity and med <= baseline_median * (1 - MIN_GAIN) and wins >= 6)
    eligible = [k for k, row in comparisons.items() if row['eligible']]
    if eligible:
        recommended = min(eligible, key=lambda k: comparisons[k]['median_seconds'])
    return {'recommended': recommended, 'comparisons': comparisons}


def worker(run):
    import torch
    import torch.distributed as dist
    from a3.gpu_ready import require_allocated_a100
    from a3.parallel.workers import parallel_group
    from a3.train.checkpoint import _all_status
    from a3.train.loop import Trainer, _max_seconds
    from a3.train.schedule import lr_ratio

    cfg = json.loads((run / 'settings.json').read_text(encoding='utf-8'))
    rank, size = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    if size != 2:
        raise ValueError('Expected exactly two ranks')
    devices = require_allocated_a100()
    if [d['uuid'] for d in devices] != cfg['devices'] or code_identity() != cfg['code']:
        raise ValueError('Research release or assigned devices changed')
    initial = Preset(**cfg['preset'])
    train = Corpus(cfg['data'], 'train', cfg['manifest'])
    result = {}
    with parallel_group(rank, size, 'nccl') as device:
        for mb, accum in LAYOUTS:
            p = replace(initial, microbatch=mb, accum=accum)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            trainer = Trainer(p, train, None, rank=rank, size=size, device=device, seed=cfg['seed'])
            rows = []
            try:
                dist.barrier(device_ids=[device.index])
                for step in range(1, STEPS + 1):
                    progress = step / 100
                    lr = p.lr * lr_ratio(progress, p.schedule, p.wsd_start)
                    before = time.monotonic()
                    row = trainer.update(lr=lr, accum=accum, progress=progress)
                    torch.cuda.synchronize(device)
                    seconds = _max_seconds(time.monotonic() - before, device)
                    if (trainer.step_count != step or row['tokens'] != step * TOKENS or seconds <= 0
                            or not all(math.isfinite(v) for v in (row['loss'], row['grad_norm'], seconds))):
                        raise ValueError('Unexpected step count, token total, or nonfinite metric')
                    if trainer.sampler.cursor != step * size * mb * accum:
                        raise ValueError('Unexpected committed data cursor')
                    rows.append(dict(step=step, seconds=seconds, **{k: row[k] for k in ('loss', 'grad_norm', 'tokens', 'lr')}))
                memory = _all_status((torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)), size)
            finally:
                trainer.close()
            del trainer
            key = f'{mb}x{accum}'
            if rank == 0:
                result[key] = dict(steps=rows, peak_bytes_by_rank=memory,
                                   median_seconds=statistics.median(r['seconds'] for r in rows[WARMUP:]),
                                   batch_hashes=batch_hashes(len(train.ids), p.seq, cfg['seed'], mb, accum))
                atomic_json(run / 'layouts.json', result)


def execute(args, preset, seed, identity):
    if not math.isfinite(args.deadline) or args.deadline - time.time() < BUDGET_SECONDS:
        raise ValueError(f'Fewer than {BUDGET_SECONDS} seconds before the assigned cutoff')
    if sys.platform != 'linux':
        raise ValueError('The NCCL probe requires Linux')
    ids = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(ids) != 2 or len(set(ids)) != 2 or not all(GPU_UUID.fullmatch(uid) for uid in ids):
        raise ValueError('Expose exactly two assigned GPUs by full UUID')
    if not (any(os.getenv(k) for k in ('SLURM_JOB_ID', 'PBS_JOBID', 'LSB_JOBID')) or os.getenv('A3_ALLOCATED_GPUS') == '1'):
        raise ValueError('Confirmed allocation required')
    data, run = args.data.resolve(strict=True), args.run.resolve()
    code, asset = code_identity(), identity['owt_manifest_sha256']
    if code != identity['trainer_sha256']:
        raise ValueError('Launch with the frozen D329 research trainer used by the archive')
    manifest = verify_manifest(data)
    if sha256(data / 'manifest.json') != asset:
        raise ValueError('OWT identity differs from the candidate screen')
    run.mkdir(mode=0o700, parents=True, exist_ok=False)
    queue = run / 'queue'
    queue.mkdir()
    with ExitStack() as stack:
        fds = [stack.enter_context(_lock(_device_lock_path(key)))
               for key in ('visible:' + ','.join(sorted(ids)), *sorted(ids))]
        busy = subprocess.check_output(['nvidia-smi', '-i', ','.join(ids), '--query-compute-apps=gpu_uuid,pid',
                                        '--format=csv,noheader'], text=True)
        if busy.strip():
            raise RuntimeError('Assigned GPUs already have compute processes')
        ctl = Supervisor(queue, data, {'code': code, 'assets': asset}, profile=STRICT_PROFILE)
        work = queue / 'worker'
        work.mkdir()
        atomic_json(work / 'settings.json', dict(devices=ids, code=code, data=str(data), manifest=manifest,
                                                preset=vars(preset), seed=seed))
        ctl.lock_fds.extend(fds)
        if cache := os.getenv('TRITON_CACHE_DIR'):
            ctl.env['TRITON_CACHE_DIR'] = cache
        else:
            (queue / 'triton-cache').mkdir()
        package = Path(sys.modules['a3'].__file__).resolve().parent
        if package.name == 'a3':
            ctl.env['PYTHONPATH'] = str(package.parent)
        ctl.env.update(A3_COLLECTIVE_TIMEOUT='35', PYTHONUNBUFFERED='1')
        start = time.time(), time.monotonic()
        if args.deadline - start[0] < BUDGET_SECONDS:
            raise ValueError('Preparation left insufficient time for the probe')
        deadline = Deadline(start[0] + BUDGET_SECONDS, start[1] + BUDGET_SECONDS)
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
                   '--max-restarts=0', str(Path(__file__).resolve()), '--worker', str(work)]
        process = ctl._process(work, command, deadline, start)
    path = work / 'layouts.json'
    rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    complete = (process['status'] == 'exited' and process['returncode'] == 0
                and process['finished_utc'] <= deadline.utc and process['finished_monotonic'] <= deadline.monotonic
                and set(rows) == {f'{mb}x{accum}' for mb, accum in LAYOUTS}
                and all(_valid_steps(layout['steps']) for layout in rows.values()))
    summary = {'formal': False, 'complete': complete, 'process': process, 'devices': ids,
               'preset': vars(preset), 'seed': seed, 'code': code, 'assets': asset,
               'layouts': rows, **select(rows, complete)}
    atomic_json(run / 'result.json', summary)
    print(json.dumps(summary, allow_nan=False))
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--checksum', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--deadline', type=float, help='UTC epoch for end of the assigned GPU window')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return 0
    if not (args.evidence and args.checksum):
        parser.error('--evidence and --checksum are required')
    try:
        p, seed, identity = load_candidate(args.evidence, args.checksum)
        if args.preview:
            print(json.dumps({'formal': False, 'preset': vars(p), 'seed': seed,
                              'assets': identity['owt_manifest_sha256'], 'code': identity['trainer_sha256'],
                              'layouts': LAYOUTS, 'steps': STEPS, 'warmup': WARMUP, 'tokens_per_step': TOKENS,
                              'gpu_budget_seconds': BUDGET_SECONDS, 'numeric_atol': ATOL,
                              'min_step_time_reduction': MIN_GAIN}))
            return 0
        if args.data is None or args.run is None or args.deadline is None:
            parser.error('--data, --run, and --deadline are required for execution')
        return execute(args, p, seed, identity)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
