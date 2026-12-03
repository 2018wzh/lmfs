import argparse
import json
import time
from pathlib import Path

_ENTRY_CLOCK = (time.time(), time.monotonic())

from .gpu_ready import OPTIONAL_PROBES
from .presets import PRESETS, RECIPES, get_preset, get_recipe


def main():
    parser = argparse.ArgumentParser(prog='python -m a3')
    commands = parser.add_subparsers(dest='command', required=True)
    contract_parser = commands.add_parser('contract', help='verify official PP/TP archives and course ABI')
    contract_parser.add_argument('--data', type=Path, default=Path('data'))
    contract_parser.add_argument('--pdf', type=Path)
    prepare = commands.add_parser('prepare', help='encode verified OWT into memmapped arrays')
    prepare.add_argument('--a1', type=Path, default=Path('../assignment1-basics'))
    prepare.add_argument('--data', type=Path, default=Path('data'))
    parallel = commands.add_parser('parallel', help='run two-rank accuracy or efficiency diagnostics')
    parallel.add_argument('--mode', choices=('accuracy', 'bench'), required=True)
    parallel.add_argument('--tasks', default='tp,pp')
    parallel.add_argument('--shapes', choices=('official', 'tiny'), default='official')
    parallel.add_argument('--data', type=Path, default=Path('data'))
    parallel.add_argument('--run', type=Path, required=True)
    parallel.add_argument('--module', type=Path)
    parallel.add_argument('--backend', choices=('gloo', 'nccl'), default='nccl')
    parallel.add_argument('--repeats', type=int, default=3)
    parallel.add_argument('--microbatches', type=int)
    preflight = commands.add_parser('preflight', help='verify assets and compile CUDA code without a device')
    preflight.add_argument('--cpu-only', action='store_true', required=True)
    preflight.add_argument('--compile-sm80', action='store_true')
    preflight.add_argument('--data', type=Path, default=Path('data'))
    preflight.add_argument('--run', type=Path)
    export = commands.add_parser('export', help='freeze both parallel entrypoints in one standalone file')
    export.add_argument('--group', required=True)
    export.add_argument('--policy', default='ieee', help='one GEMM or a frozen forward:dx:dw triple')
    export.add_argument('--out', type=Path, required=True)
    export.add_argument('--row-chunks', type=int, default=1)
    export.add_argument('--pp-schedule', choices=('gpipe', '1f1b', 'bw_priority'), default='1f1b')
    for flag in ('overlap', 'gelu-epilogue', 'dgelu-layout', 'graph'):
        export.add_argument('--' + flag, action='store_true')
    export.add_argument('--row-backend', choices=('nccl', 'ipc', 'auto'), default='nccl')

    train = commands.add_parser('train', help='run or resume an independent data-parallel training run')
    train.add_argument('--preset', choices=PRESETS, default='xl')
    train.add_argument('--projection-precision', choices=('baseline', 'int8', 'int8_dw'), default='baseline',
                       help='experimental blockwise INT8 forward/dX; int8_dw also quantizes dW')
    train.add_argument('--run', type=Path, required=True)
    train.add_argument('--data', type=Path, default=Path('data'))
    train.add_argument('--backend', choices=('gloo', 'nccl'), default='nccl')
    train.add_argument('--steps', type=int, default=2)
    train.add_argument('--formal', action='store_true')
    train.add_argument('--resume', type=Path)
    train.add_argument('--scale', choices=('tiny', 'full'), default='full')
    train.add_argument('--tiny-data', action='store_true')
    train.add_argument('--validation', choices=('tiny', 'official'), default='tiny')
    train.add_argument('--wandb', action='store_true')
    train.add_argument('--wandb-project', default='lmfs-assignment3')
    train.add_argument('--wandb-entity')
    train.add_argument('--seed', type=int, default=336)
    matrix = commands.add_parser('matrix', help='list, run, or compare registered experiments')
    modes = matrix.add_mutually_exclusive_group()
    modes.add_argument('--list', action='store_true')
    modes.add_argument('--ids')
    modes.add_argument('--compare', nargs='+', type=Path)
    matrix.add_argument('--tiers', default='p0,p1,p2')
    matrix.add_argument('--scale', choices=('tiny', 'full'), default='tiny')
    matrix.add_argument('--backend', choices=('gloo', 'nccl'), default='gloo')
    matrix.add_argument('--steps', type=int, default=2)
    matrix.add_argument('--data', type=Path, default=Path('data'))
    matrix.add_argument('--run', type=Path)
    matrix.add_argument('--width', type=int)
    matrix.add_argument('--depth', type=int)
    matrix.add_argument('--lr-scale', type=float, default=1.)
    matrix.add_argument('--seed', type=int, default=336)
    estimates = commands.add_parser('estimate', help='count registered parameters and estimate compute and memory')
    estimates.add_argument('--preset', choices=tuple(PRESETS) + tuple(RECIPES), required=True)
    estimates.add_argument('--scale', choices=('tiny', 'full'), default='full')
    gpu = commands.add_parser('gpu-preflight', help='run checks on the assigned A100 pair')
    gpu.add_argument('--run', type=Path, required=True)
    gpu.add_argument('--probe', choices=('required', *OPTIONAL_PROBES), default='required')
    sync = commands.add_parser('wandb-sync', help='upload missing locally recorded events')
    sync.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'contract':
        from .assets import contract

        print(contract(args.data, args.pdf))
    elif args.command == 'prepare':
        from .owt import prepare_owt

        print(prepare_owt(args.a1, args.data))
    elif args.command == 'parallel':
        from .parallel.evaluate import evaluate_parallel

        options = vars(args)
        options.pop('command')
        evaluate_parallel(**options)
    elif args.command == 'preflight':
        from .preflight import cpu_preflight

        run = args.run or Path('runs') / f'preflight-{time.time_ns()}'
        print(cpu_preflight(data=args.data, run=run, compile_sm80=args.compile_sm80))
    elif args.command == 'export':
        from .export import export_submission

        options = vars(args)
        options.pop('command')
        path, digest = export_submission(**options)
        print(f'{digest}  {path}')
    elif args.command == 'train':
        from dataclasses import replace

        from .train.loop import launch_train

        p = get_preset(args.preset, tiny=args.scale == 'tiny')
        p = replace(p, projection_precision=args.projection_precision)
        if args.scale == 'tiny' and not args.tiny_data:
            p = replace(p, vocab=32000)
        options = vars(args)
        for key in ('command', 'preset', 'scale', 'projection_precision'):
            del options[key]
        print(launch_train(p, entry_clock=_ENTRY_CLOCK, **options))
    elif args.command == 'matrix':
        from dataclasses import asdict

        from .matrix import compare_curves, run_matrix

        if args.list:
            print(json.dumps({k: asdict(v) for k, v in RECIPES.items() if v.tier in args.tiers.split(',')}, indent=2))
        elif args.compare:
            print(json.dumps(compare_curves(args.compare), indent=2))
        else:
            if args.run is None:
                parser.error('matrix execution requires --run')
            options = vars(args)
            for key in ('command', 'list', 'compare'):
                del options[key]
            print(run_matrix(**options))
    elif args.command == 'estimate':
        from .matrix import estimate

        select = get_preset if args.preset in PRESETS else get_recipe
        print(json.dumps(estimate(select(args.preset, tiny=args.scale == 'tiny')), indent=2))
    elif args.command == 'gpu-preflight':
        from .gpu_ready import gpu_preflight

        gpu_preflight(args.run, args.probe)
    elif args.command == 'wandb-sync':
        from .wandb_config import sync_metrics

        print(sync_metrics(args.run))


if __name__ == '__main__':
    main()
