import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from .assets import atomic_json, sha256
from .presets import RECIPES, get_recipe


def _checkpoints(trainer, run, identity, clock, *, validate_once):
    import torch

    from .train.checkpoint import Checkpoints
    from .train.loop import validate

    cp = Checkpoints(run, identity)
    if validate_once:
        report = validate(trainer.model, trainer.valid, trainer.average, trainer.step_count,
                          trainer.rank, trainer.size, trainer.device)
        trainer.history.append({**report, 'step': trainer.step_count, 'tokens': trainer.tokens,
                                'elapsed_seconds': clock.elapsed(), 'formal': False})
    before = trainer.state_dict(clock, None, 900, {'step': 0., 'save': 0., 'valid': 0.})
    path = cp.save(trainer.step_count, before)
    after = cp.load(path)
    if any(not torch.equal(value.cpu(), after['raw'][name]) for name, value in before['raw'].items()):
        raise AssertionError('Reloaded checkpoint weights differ from live weights')
    return after


def _recipe_run(recipe_id, p, rank, device, settings, run):
    import torch

    from .tracking import init_tracking, log_training_metrics, log_validation_metrics
    from .owt import Corpus
    from .train.loop import TinyCorpus, Trainer, _max_seconds
    from .train.schedule import TrainingClock, accum_at, lr_ratio

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    if settings['manifest']:
        train, valid = (Corpus(Path(settings['data']) / 'owt', s, settings['manifest']) for s in ('train', 'valid'))
        valid.offsets = valid.offsets[:6]
    else:
        train, valid = (TinyCorpus(p, s) for s in ('train', 'valid'))
    ident = {'recipe': recipe_id, 'preset': asdict(p), 'code': settings['code'], 'assets': settings['assets'],
             'seed': settings['seed'], 'rank_count': 2, 'backend': settings['backend']}
    writer = init_tracking(run, config=ident, provider='local') if rank == 0 else None
    clock = TrainingClock(time.time(), time.monotonic())
    trainer = Trainer(p, train, valid, rank=rank, size=2, device=device, seed=settings['seed'])
    last = None
    try:
        for i in range(settings['steps']):
            # Step-mode sampling deliberately sees warmup and cooldown choices
            # within a short matrix run; never feeds this clock into formal runs.
            progress = 0.01 + 0.89 * i / (settings['steps'] - 1)
            before = time.monotonic()
            last = trainer.update(lr=p.lr * lr_ratio(progress, p.schedule, p.wsd_start),
                                  accum=accum_at(p, progress), progress=progress)
            step_seconds = _max_seconds(time.monotonic()-before, device)
            if writer is not None:
                log_training_metrics(writer, trainer.step_count, clock.elapsed(), step_seconds=step_seconds, **last)
            if i == 0:
                state = _checkpoints(trainer, run, ident, clock, validate_once=True)
                trainer.close()
                trainer = None
                trainer = Trainer(p, train, valid, rank=rank, size=2, device=device, seed=settings['seed'])
                trainer.load_state_dict(state)
        state = _checkpoints(trainer, run, ident, clock, validate_once=settings['steps'] > 1)
        if writer is not None:
            for valid in state['validation']:
                event = {k: value for k, value in valid.items() if k not in ('step', 'elapsed_seconds')}
                log_validation_metrics(writer, valid['step'], valid['elapsed_seconds'], **event)
        result = {'state': 'ok', 'config': ident, 'resumed': True, 'tokens': trainer.tokens,
                  'steps': trainer.step_count, 'elapsed_seconds': clock.elapsed(), 'final_train_nll': last['main_loss'],
                  'final_validation_nll': trainer.history[-1]['loss'], 'validation': trainer.history,
                  'dp_backend': trainer.reducer.backend}
        if device.type == 'cuda':
            result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        return result
    finally:
        if trainer is not None:
            trainer.close()


def _run_rank(rank, settings):
    import torch
    import torch.distributed as dist

    from .parallel.workers import parallel_group

    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    run = Path(settings['run'])
    summary = {}
    with parallel_group(rank, 2, settings['backend']) as device:
        for recipe_id in settings['recipes']:
            recipe = RECIPES[recipe_id]
            if recipe.gpu_required and device.type != 'cuda':
                summary[recipe_id] = {'state': 'gpu_required'}
                continue
            sub = run / recipe_id
            if rank == 0:
                sub.mkdir()
            dist.barrier()
            try:
                if recipe_id == 'ipc_sum':
                    from .export import export_submission
                    from .parallel.evaluate import evaluate_parallel

                    module = sub / 'ipc_sum.py'
                    if rank == 0:
                        export_submission(group='ipc_sum', policy='ieee', out=module, row_backend='ipc')
                    dist.barrier()
                    ipc_shape = 'tiny' if settings['tiny'] else 'official'
                    for mode in ('accuracy', 'bench'):
                        evaluate_parallel(mode=mode, tasks='tp', shapes=ipc_shape, data=settings['data'],
                                          run=sub / mode, module=module, backend='nccl')
                    output = {'state': 'ok', 'shape': ipc_shape, 'parallel_report': str(sub / 'bench/report.json')}
                else:
                    p = get_recipe(recipe_id, tiny=settings['tiny'], width=settings['width'] if recipe_id == 'mup_width' else None,
                                   depth=settings['depth'] if recipe_id == 'completep_depth' else None, lr_scale=settings['lr_scale'])
                    output = _recipe_run(recipe_id, p, rank, device, settings, sub)
            except (Exception, SystemExit) as exc:
                output = {'state': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
            outputs = [None, None]
            try:
                dist.all_gather_object(outputs, output)
            except RuntimeError as exc:
                if rank == 0:
                    summary[recipe_id] = {'state': 'failed', 'reason': str(exc), 'rank0': output}
                    atomic_json(run / 'matrix.json', summary)
                raise
            failures = [item for item in outputs if item['state'] != 'ok']
            summary[recipe_id] = outputs[0] if not failures else {'state': 'failed', 'ranks': outputs}
            if rank == 0:
                atomic_json(sub / 'result.json', summary[recipe_id])
                atomic_json(run / 'matrix.json', summary)
                print(recipe_id, summary[recipe_id]['state'], flush=True)
        if rank == 0:
            atomic_json(run / 'matrix.json', summary)
    if any(x['state'] == 'failed' for x in summary.values()):
        raise SystemExit('One or more matrix candidates failed; see matrix.json')


def run_matrix(*, tiers, ids, scale, backend, steps, run, data, width=None, depth=None, lr_scale=1., seed=336):
    from .parallel.workers import spawn_parallel

    from .owt import verify_manifest
    from .train.checkpoint import code_identity

    chosen = ids.split(',') if ids else [k for k, v in RECIPES.items() if v.tier in tiers.split(',')]
    if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - RECIPES.keys() or steps < 2:
        raise ValueError('Choose registered IDs and run at least two updates')
    if backend == 'nccl':
        from .gpu_ready import require_allocated_a100

        require_allocated_a100()
        if int(os.environ.get('WORLD_SIZE', '0')) != 2:
            raise ValueError('CUDA matrix needs two torchrun ranks')
    run = Path(run).resolve()
    data = Path(data).resolve()
    external = 'RANK' in os.environ
    rank = int(os.environ.get('RANK', '0'))
    if rank == 0:
        run.mkdir(parents=True, exist_ok=False)
    manifest = verify_manifest(data / 'owt') if scale == 'full' else None
    settings = {'run': str(run), 'recipes': chosen, 'tiny': scale == 'tiny', 'backend': backend,
                'steps': steps, 'data': str(data), 'manifest': manifest, 'seed': seed, 'width': width, 'depth': depth,
                'lr_scale': lr_scale, 'assets': sha256(data / 'owt/manifest.json') if manifest else 'tiny-generated-v1',
                'code': code_identity()}
    if external:
        _run_rank(rank, settings)
    else:
        spawn_parallel(_run_rank, args=(settings,))
    return run / 'matrix.json'


def _validation_history(run):
    result_path = run / 'result.json'
    result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.is_file() else {}
    branch, history = 0, []
    metrics = run / 'metrics.jsonl'
    if metrics.is_file():
        with metrics.open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                if row['kind'] == 'branch':
                    branch = row['branch_id']
                    history = row['parent_validation']
                elif row['kind'] == 'valid' and row.get('branch_id', 0) == branch:
                    history.append(row)
    if result.get('branch_id', 0) == branch and 'validation' in result:
        history = result['validation']
    return list({row['step']: row for row in history if row.get('timely', True)}.values())


def compare_curves(runs):
    histories = {str(run): _validation_history(run) for run in map(Path, runs)}
    if not all(histories.values()):
        raise ValueError('Each run must contain validation points')
    result = {}
    for axis in ('tokens', 'elapsed_seconds'):
        horizon = min(max(r[axis] for r in data) for data in histories.values())
        matched = {}
        for run, rows in histories.items():
            before = max((r for r in rows if r[axis] <= horizon), key=lambda r: r[axis], default=None)
            after = min((r for r in rows if r[axis] >= horizon), key=lambda r: r[axis], default=None)
            if before is None or after is None:
                matched[run] = None
            elif before[axis] == horizon:
                matched[run] = {'loss': before['loss'], 'observed': True, 'steps': [before['step']]}
            else:
                fraction = (horizon - before[axis]) / (after[axis] - before[axis])
                matched[run] = {'loss': before['loss'] + fraction * (after['loss'] - before['loss']),
                                'observed': False, 'steps': [before['step'], after['step']]}
        result[axis] = {'shared_cutoff': horizon, 'points': matched}
    return result


def estimate(p):
    import torch

    from .train.model import Model

    model = Model(p, torch.device('meta'))
    unique = sum(record.tensor.numel() for record in model.params.values())
    groups = sorted({(r.role, r.init_std, r.lr_scale, r.eps_scale, r.decay_scale)
                     for r in model.params.values()}, key=str)
    embed = p.vocab * p.width
    physical_depth = p.layers // 2 if p.variant == 'looped_moe' else p.layers
    active = unique
    if p.variant in ('moe', 'looped_moe'):
        expert_width = p.moe_width if p.moe_width is not None else max(1, p.ff // 2)
        active -= physical_depth * (8 - 2) * 3 * p.width * expert_width
    if p.variant == 'peer':
        active -= max(0, p.peer_side**2 - min(32, p.peer_side**2)) * 2 * p.width
    if p.variant == 'engram':
        active -= (4093 - 1) * 32 * 4
    def attention_pairs(window):
        if window is None:
            return 0
        width = min(window, p.seq) if window else p.seq
        return p.seq * width - width * (width - 1) // 2

    pairs = sum(attention_pairs(window) for _, window in model.sites)
    repeat_compute = 0
    if p.variant == 'looped_moe':
        for name, record in model.params.items():
            if name.startswith('layers.') and not name.endswith(('.v1_logit', '.unet_alpha')):
                repeat_compute += record.tensor.numel()
        repeat_compute -= physical_depth * (8 - 2) * 3 * p.width * expert_width
    recompute_blocks = (p.layers + p.recompute_every - 1) // p.recompute_every if p.recompute and not model.moe else 0
    updates = p.tokens_per_update
    flops = 6 * max(0, active - embed + repeat_compute) * updates + 12 * p.width * pairs * (updates // p.seq)
    return {'preset': p.name, 'unique_params': unique, 'active_parameter_proxy': active,
            'tokens_per_update': updates, 'attention_pairs_per_sequence_before_document_masks': pairs,
            'parameter_groups': [dict(zip(('role', 'init_std', 'lr_scale', 'eps_scale', 'decay_scale'), row, strict=True))
                                 for row in groups], 'readout_scale': model.readout_scale,
            'flops_proxy_per_update': flops, 'physical_depth': physical_depth, 'effective_depth': p.layers,
            'fp32_master_bytes_per_rank': 4 * unique, 'fp32_gradient_bytes_per_rank': 4 * unique,
            'adam_moments_bytes_per_rank': 8 * unique // (2 if p.sharded else 1),
            'recompute_blocks': recompute_blocks,
            'fp32_checkpoint_boundary_bytes_per_microbatch': 4 * p.microbatch * p.seq * p.width * recompute_blocks,
            'bf16_materialized_logits_bytes': 0 if p.cce else 2 * p.microbatch * p.seq * p.vocab}
