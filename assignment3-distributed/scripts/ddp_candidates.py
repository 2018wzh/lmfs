"""Print frozen DDP candidate presets; never launch training or create run directories."""

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

from a3.owt import SEQ, VALID_NUM
from a3.presets import get_preset
from a3.train.schedule import BUDGET_SECONDS, VALID_EVERY

ADAM_LRS = (1e-3, 1.5e-3, 2e-3)
MUON_LRS = (.005, .01, .015, .02)
SIZES = ('d329', 'd581', 'd937', 'xl')
WSD_START = .675


def _combo(size, lr, muon_lr, qk):
    return replace(get_preset(size), microbatch=2, accum=4, recompute=False, schedule='wsd_end',
                   wsd_start=WSD_START, local=1024, init='zero_residual', doc=True, v1=.5,
                   cautious=True, optimizer='muon', lr=lr, muon_lr=muon_lr, qk=qk)


def candidates(phase, *, adam_lr=None, muon_lr=None, qk=False, seconds=3600, attnres=False):
    if phase == 'throughput':
        baseline = replace(get_preset('xl'), local=1024, schedule='wsd_end')
        return {'xl-baseline': baseline}, 600, 300, 337
    if phase == 'sweep':
        # One-factor-at-a-time around the shared center; a separate all-AdamW control.
        center = _combo('xl', ADAM_LRS[0], .01, qk)
        entries = {'adamw-control': replace(center, optimizer='adamw')}
        entries.update((f'muon-{rate:g}', replace(center, muon_lr=rate)) for rate in MUON_LRS)
        entries.update((f'aux-adam-{rate:g}', replace(center, lr=rate)) for rate in ADAM_LRS[1:])
        if attnres:
            # AttnRes cannot use V1. Compare it only against the V1-off control.
            entries['no-v1-control'] = replace(center, v1=0.)
            entries['attnres-block'] = replace(entries['no-v1-control'], variant='attnres_block')
        return entries, 600, 150, 336
    if adam_lr is None or muon_lr is None:
        raise ValueError('Set both peak learning rates from the sweep before preparing the size or formal presets')
    entries = {size: _combo(size, adam_lr, muon_lr, qk) for size in SIZES}
    if phase == 'sizes':
        if seconds not in (3600, 5400, 7200):
            raise ValueError('Size runs must have equal budgets of 3600, 5400 or 7200 seconds per model')
        return entries, seconds, 300, 337
    if phase == 'formal':
        return entries, BUDGET_SECONDS, VALID_EVERY, 337
    raise ValueError(f'Unknown phase: {phase}')


def _rank_sizes(root, presets, budget, cadence, seed):
    from a3.matrix import compare_curves
    from a3.scripts.ddp_rescreen import _points, _read, _tail_score, _terminal

    identity = None
    rows, runs = [], []
    for key, p in presets.items():
        run = root / key
        meta, result = (_read(run / file) for file in ('run.json', 'result.json'))
        expected = {'preset': asdict(p), 'seed': seed, 'budget_seconds': budget,
                    'valid_every_seconds': cadence, 'formal': False, 'world_size': 2,
                    'backend': 'nccl', 'validation': 'official', 'branch_id': 0}
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f'{key}: run settings do not match the fresh size-phase preset')
        devices = tuple(d['uuid'] for d in meta['cuda_devices'])
        context = meta['assets'], meta['code'], devices, meta['environment']
        if (len(devices) != 2 or len(set(devices)) != 2
                or any(not uid or not uid.startswith('GPU-') for uid in devices)
                or not context[0] or not context[1] or (identity is not None and identity != context)):
            raise ValueError(f'{key}: compare only the same physical pair, code, data and runtime')
        identity = context
        terminal = _terminal(result, budget)
        score = _tail_score(result, budget)
        points = _points(result, budget)
        if (result.get('branch_id') != 0 or result.get('published_checkpoint_step') != result['steps']
                or terminal is None or score is None or len(points) != len(result['validation'])
                or any(b['elapsed_seconds'] <= a['elapsed_seconds'] for a, b in zip(points, points[1:]))):
            raise ValueError(f'{key}: missing a timely terminal checkpoint or eight distinct validation points')
        tail = points[-8:]
        times = [point['elapsed_seconds'] / 3600 for point in tail]
        center = math.fsum(times) / len(tail)
        slope = (math.fsum((t - center) * (point['loss'] - score) for t, point in zip(times, tail, strict=True))
                 / math.fsum((t - center) ** 2 for t in times))
        rows.append({'candidate': key, 'last8': score, 'terminal_nll': terminal['loss'],
                     'last8_slope_nll_per_hour': slope, 'tokens_per_second': result['tokens'] / budget})
        runs.append(run)
    return {'formal': False, 'observed_ranking': sorted(rows, key=lambda row: row['last8']),
            'matched_curves': compare_curves(runs)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('throughput', 'sweep', 'sizes', 'formal'))
    parser.add_argument('--adam-lr', type=float)
    parser.add_argument('--muon-lr', type=float)
    parser.add_argument('--qk', action='store_true')
    parser.add_argument('--attnres', action='store_true', help='include a matched V1-off AttnRes pair in the sweep')
    parser.add_argument('--seconds', type=int, default=3600, help='size-phase budget per model')
    parser.add_argument('--candidate', help='print only this complete JSON Preset for train --config')
    parser.add_argument('--results-root', type=Path, help='read completed size runs at ROOT/<size> and rank the observed curves')
    args = parser.parse_args(argv)
    try:
        if args.phase == 'formal' and args.candidate is None:
            raise ValueError('Name a size selected by the cross-size experiment with --candidate')
        if args.results_root is not None and (args.phase != 'sizes' or args.candidate is not None):
            raise ValueError('--results-root requires the sizes phase without --candidate')
        if args.phase != 'sweep' and args.attnres:
            raise ValueError('--attnres is only available in the sweep')
        if args.phase in ('throughput', 'sweep') and (args.adam_lr is not None or args.muon_lr is not None):
            raise ValueError('Only size and formal presets take peak LR overrides')
        presets, budget, cadence, seed = candidates(args.phase, adam_lr=args.adam_lr, muon_lr=args.muon_lr,
                                                     qk=args.qk, seconds=args.seconds, attnres=args.attnres)
        if args.results_root is not None:
            payload = _rank_sizes(args.results_root, presets, budget, cadence, seed)
        elif args.candidate is not None:
            if args.candidate not in presets:
                raise ValueError(f'Unknown candidate {args.candidate!r}; choose from {", ".join(presets)}')
            payload = asdict(presets[args.candidate])
        else:
            payload = {'phase': args.phase, 'formal': False, 'backend': 'nccl', 'validation': 'official',
                       'validation_shape': [VALID_NUM, SEQ], 'seed': seed, 'budget_seconds': budget,
                       'total_budget_seconds': len(presets) * budget, 'valid_every_seconds': cadence,
                       'presets': {key: asdict(p) for key, p in presets.items()}}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
