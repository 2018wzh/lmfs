import argparse
import json
import time
from pathlib import Path

_ENTRY_CLOCK = (time.time(), time.monotonic())

from .gpu_ready import OPTIONAL_PROBES
from .presets import PRESETS, RECIPES, get_preset, get_recipe
from .tracking import DEFAULT_LOGGER, DEFAULT_PROJECT, LOGGERS


def _training_preset(args):
    from dataclasses import fields, replace
    from typing import get_args

    from .presets import Preset, matches_architecture

    source = args.from_run
    if source is not None and args.resume is not None:
        raise ValueError('--from-run initializes from scratch and cannot be used with --resume')
    if args.formal and args.resume is not None:
        raise ValueError('Formal training must start from scratch without --resume')
    if args.resume is not None and args.preset is None and args.config is None:
        source = args.run
    legacy = {}
    metadata = None
    if source is not None or args.config is not None:
        if args.scale is not None or args.projection_precision is not None:
            raise ValueError('--config and run-based presets cannot be combined with architecture overrides')
        path = (source / 'run.json' if source is not None else args.config).resolve()
        values = json.loads(path.read_text(encoding='utf-8'))
        if source is not None:
            if not isinstance(values, dict) or 'preset' not in values:
                raise ValueError(f'{path}: missing run preset')
            metadata = values
            values = values['preset']
        if not isinstance(values, dict):
            raise ValueError(f'{path}: preset must be a JSON object')
        schema = {f.name: f for f in fields(Preset)}
        missing, unknown = schema.keys() - values.keys(), values.keys() - schema.keys()
        if source is not None:
            legacy = {name: schema[name].default for name in sorted(missing & {'recompute_every', 'muon_lr', 'wsd_start'})}
            missing -= legacy.keys()
        if missing or unknown:
            raise ValueError(f'{path}: missing fields {sorted(missing)}, unknown fields {sorted(unknown)}')
        values = legacy | values
        for name, field in schema.items():
            allowed = get_args(field.type) or (field.type,)
            value_type = type(values[name])
            if value_type not in allowed and not (value_type is int and float in allowed):
                raise ValueError(f'{path}: wrong type for {name}')
        p = Preset(**values)
    else:
        path = None
        p = get_preset(args.preset or 'xl', tiny=args.scale == 'tiny')
        if args.projection_precision is not None:
            p = replace(p, projection_precision=args.projection_precision)
        if args.scale == 'tiny' and not args.tiny_data:
            p = replace(p, vocab=32000)
    if args.expected_architecture is not None and not matches_architecture(p, args.expected_architecture):
        raise ValueError(f'Configuration does not match {args.expected_architecture} architecture')
    if args.seed is None:
        if args.resume is None:
            args.seed = 336
        else:
            meta_path = args.run / 'run.json'
            resume_meta = metadata if source == args.run else json.loads(meta_path.read_text(encoding='utf-8'))
            if not isinstance(resume_meta, dict) or type(resume_meta.get('seed')) is not int:
                raise ValueError(f'{meta_path}: missing run seed')
            args.seed = resume_meta['seed']
    return p, {'preset_source': str(path) if path is not None else None, 'legacy_preset_defaults': legacy}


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
    export.add_argument('--policy', default='ieee', help='TP GEMM or frozen forward:dx:dw triple')
    export.add_argument('--pp-policy', help='PP GEMM or frozen forward:dx:dw triple (defaults to --policy)')
    destination = export.add_mutually_exclusive_group(required=True)
    destination.add_argument('--out', type=Path)
    destination.add_argument('--publish-dir', type=Path, help='publish a verified immutable pair and its pointer')
    export.add_argument('--row-chunks', type=int, default=1)
    export.add_argument('--row-overlap', action='store_true', help='overlap TP forward GEMMs with row reductions')
    export.add_argument('--pp-schedule', choices=('gpipe', '1f1b', 'bw_priority'), default='1f1b')
    export.add_argument('--pp-dw-group', type=int, choices=(1, 2, 4, 8, 16, 32), default=1)
    export.add_argument('--pp-dw-ordered', action='store_true', help='preserve FIFO IEEE dW additions within each group')
    export.add_argument('--tp-pack-qkv', action='store_true', help='combine rank-local forward Q/K/V projections')
    export.add_argument('--tp-sum-ffn-backward', action='store_true', help='reduce final FFN gradients for out.sum()')
    for flag in ('overlap', 'gelu-epilogue', 'dgelu-layout', 'graph'):
        export.add_argument('--' + flag, action='store_true')
    export.add_argument('--row-backend', choices=('nccl', 'ipc', 'auto'), default='nccl')

    train = commands.add_parser('train', help='run or resume an independent data-parallel training run')
    source = train.add_mutually_exclusive_group()
    source.add_argument('--preset', choices=PRESETS)
    source.add_argument('--config', type=Path, help='complete JSON Preset')
    source.add_argument('--from-run', type=Path, help='reuse only a prior run preset; initialize from scratch')
    train.add_argument('--expected-architecture', choices=PRESETS)
    train.add_argument('--projection-precision', choices=('baseline', 'int8', 'int8_dw'),
                       help='experimental blockwise INT8 forward/dX; int8_dw also quantizes dW')
    train.add_argument('--run', type=Path, required=True)
    train.add_argument('--data', type=Path, default=Path('data'))
    train.add_argument('--backend', choices=('gloo', 'nccl'), default='nccl')
    clock = train.add_mutually_exclusive_group()
    clock.add_argument('--steps', type=int)
    clock.add_argument('--budget-seconds', type=float)
    train.add_argument('--valid-every-seconds', type=float)
    train.add_argument('--validation-reserve-seconds', type=float)
    train.add_argument('--checkpoint-reserve-seconds', type=float)
    train.add_argument('--diagnostic-every', type=int, default=0)
    train.add_argument('--preview', action='store_true')
    train.add_argument('--formal', action='store_true')
    train.add_argument('--resume', type=Path)
    train.add_argument('--scale', choices=('tiny', 'full'))
    train.add_argument('--tiny-data', action='store_true')
    train.add_argument('--validation', choices=('tiny', 'official'), default='tiny')
    logging_backend = train.add_mutually_exclusive_group()
    logging_backend.add_argument('--logger', choices=LOGGERS, default=DEFAULT_LOGGER)
    logging_backend.add_argument('--wandb', dest='logger', action='store_const', const='wandb',
                                 help='explicitly log to W&B instead of SwanLab')
    train.add_argument('--swanlab-project', default=DEFAULT_PROJECT)
    train.add_argument('--swanlab-workspace')
    train.add_argument('--wandb-project', default=DEFAULT_PROJECT)
    train.add_argument('--wandb-entity')
    train.add_argument('--wandb-verified-run', help='existing uploaded entity/project/run_id required to launch formal training')
    train.add_argument('--seed', type=int)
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
    gpu.add_argument('--data', type=Path)
    gpu.add_argument('--probe', choices=('required', *OPTIONAL_PROBES), default='required')
    sync = commands.add_parser('wandb-sync', help='upload missing locally recorded events')
    sync.add_argument('--run', type=Path, required=True)
    wandb_check = commands.add_parser('wandb-check', help='check access to an already uploaded run without training')
    wandb_check.add_argument('--reference', required=True, help='entity/project/run_id')
    wandb_check.add_argument('--project', default='lmfs-assignment3')
    wandb_check.add_argument('--entity')
    commands.add_parser('swanlab-check', help='check SwanLab credentials without creating an experiment')
    swanlab_sync = commands.add_parser('swanlab-sync', help='upload a SwanLab offline log directory')
    swanlab_sync.add_argument('--logdir', type=Path, required=True)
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
        from .export import export_submission, publish_submission

        options = vars(args)
        options.pop('command')
        directory = options.pop('publish_dir')
        if directory is not None:
            options.pop('out')
            path, digest = publish_submission(directory, **options)
        else:
            path, digest = export_submission(**options)
        print(f'{digest}  {path}')
    elif args.command == 'train':
        from dataclasses import asdict

        from .train.loop import launch_train, training_plan

        try:
            if args.tiny_data and args.config is None and args.from_run is None and args.scale != 'tiny' and args.resume is None:
                raise ValueError('--tiny-data requires --scale tiny or a compatible explicit configuration')
            p, source = _training_preset(args)
            options = {k: v for k, v in vars(args).items() if k not in (
                'command', 'preset', 'scale', 'projection_precision', 'config', 'from_run', 'preview', 'expected_architecture')}
            plan = training_plan(p, **options)
        except (OSError, ValueError, TypeError) as exc:
            parser.error(str(exc))
        if args.preview:
            print(json.dumps({'preset': asdict(p), 'seed': args.seed, **plan, **source,
                              'resume': str(args.resume.resolve()) if args.resume else None}, allow_nan=False, indent=2))
        else:
            print(launch_train(p, entry_clock=_ENTRY_CLOCK, **options, **source))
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

        gpu_preflight(args.run, args.probe, data=args.data)
    elif args.command == 'wandb-sync':
        from .tracking import sync_wandb_metrics

        print(sync_wandb_metrics(args.run))
    elif args.command == 'wandb-check':
        from .tracking import verify_wandb_run

        _, url = verify_wandb_run(args.reference, project=args.project, entity=args.entity)
        print(url)
    elif args.command in ('swanlab-check', 'swanlab-sync'):
        from .tracking import check_swanlab, sync_swanlab

        try:
            if args.command == 'swanlab-check':
                check_swanlab()
                print('SwanLab authentication verified')
            else:
                sync_swanlab(args.logdir)
        except Exception as exc:
            parser.error(f'{args.command} failed ({type(exc).__name__})')


if __name__ == '__main__':
    main()
