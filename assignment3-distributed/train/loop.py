import math
import os
import shutil
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ..assets import atomic_json, environment, sha256
from ..owt import Corpus, SEQ, VALID_NUM, SlotSampler, document_ids, verify_manifest
from ..parallel.workers import parallel_group, spawn_parallel
from ..presets import Preset
from ..tracking import (DEFAULT_LOGGER, DEFAULT_PROJECT, LOGGERS, finish_tracking, init_tracking,
                        log_resume_metrics, log_training_metrics, log_validation_metrics, verify_wandb_run)
from .checkpoint import Checkpoints, _all_status, code_identity
from .distributed import GradientReducer
from .model import Model
from .optim import Optimizer
from .schedule import BUDGET_SECONDS, VALID_EVERY, TrainingClock, WeightAverage, accum_at, last8, lr_ratio, wsd_decay_progress


def _sum(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor, dist.ReduceOp.SUM)
    return tensor


def _max_seconds(seconds, device):
    out = torch.tensor(seconds, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(out, dist.ReduceOp.MAX)
    return out.item()


def _rank_choice(value, rank):
    if dist.is_initialized():
        shared = [value if rank == 0 else None]
        dist.broadcast_object_list(shared, src=0)
        return shared[0]
    return value


class TinyCorpus:
    """Deterministic token stream for numerical comparisons only."""

    length = 421

    def __init__(self, preset, split):
        rng = np.random.Generator(np.random.PCG64(123 if split == 'train' else 321))
        if not 1 <= preset.seq < self.length:
            raise ValueError('Tiny corpus cannot supply one complete window')
        self.ids = rng.integers(1, preset.vocab, self.length, dtype=np.uint16)
        self.eos = np.arange(3, len(self.ids), 7, dtype=np.int64)
        self.ids[self.eos] = 0
        self.offsets = np.arange(min(6, (self.length - 1) // preset.seq)) * preset.seq if split == 'valid' else None

    def batch(self, offsets, seq, *, docs=False):
        ids = np.stack([self.ids[start:start + seq + 1] for start in offsets]).astype(np.int64)
        document = np.stack([document_ids(self.eos, start, start + seq + 1) for start in offsets]) if docs else None
        return ids, document


def _host_batch(corpus, offsets, p, pin, *, training):
    ids, docs = corpus.batch(offsets, p.seq, docs=p.doc or (training and p.has_aux))
    if ids.min() < 0 or ids.max() >= p.vocab:
        raise ValueError('Corpus token IDs must be within the vocabulary')
    count = 0
    if training and p.has_aux:
        count = (int(((docs[:, :-2] == docs[:, 1:-1]) & (docs[:, 1:-1] == docs[:, 2:])).sum())
                 if docs is not None else len(ids) * (p.seq - 1))
    ids = torch.from_numpy(ids)
    docs = torch.from_numpy(docs) if docs is not None else None
    if pin:
        ids = ids.pin_memory()
        if docs is not None:
            docs = docs.pin_memory()
    return ids, docs, count


def _to_device(batch, device):
    ids, docs, _ = batch
    return ids.to(device, non_blocking=True), docs.to(device, non_blocking=True) if docs is not None else None


@torch.no_grad()
def validate(model, corpus, average, step, rank, size, device):
    p = model.preset
    slots = corpus.offsets[rank::size]
    average.before_validation(step)
    nll = torch.zeros((), dtype=torch.float64, device=device)
    count = torch.zeros((), dtype=torch.int64, device=device)
    failure = None
    try:
        with average.validation_weights():
            for i in range(0, len(slots), p.microbatch):
                batch = _host_batch(corpus, slots[i:i + p.microbatch], p, device.type == 'cuda', training=False)
                ids, docs = _to_device(batch, device)
                main, _, _, _ = model.losses(ids, docs, training=False, _validated_ids=True)
                nll.add_(main.sum(dtype=torch.float64))
                count.add_(main.numel())
    except (OSError, RuntimeError, ValueError) as exc:
        failure = f'{type(exc).__name__}: {exc}'
    if any(errors := _all_status(failure, size)):
        raise ValueError(f'Validation batch failed: {errors}')
    total, actual = _sum(nll).item(), _sum(count).item()
    expected = len(corpus.offsets) * p.seq
    if actual != expected or not math.isfinite(total):
        raise ValueError(f'Invalid validation NLL/count: {total}/{actual} (expected {expected})')
    return {'loss': total / actual, 'nll_sum': total, 'count': actual, 'shape': [len(corpus.offsets), p.seq],
            'rank_shapes': [[len(corpus.offsets[i::size]), p.seq] for i in range(size)], 'weight_source': average.weight_source}


class GraphUpdate:
    def __init__(self, mode, device, batches, warmup, capture):
        if device.type != 'cuda':
            raise ValueError(f'{mode} requires CUDA')
        self.batches = [(torch.empty_like(x), torch.empty_like(d) if d is not None else None) for x, d in batches]
        self.copy(batches)
        current, side = torch.cuda.current_stream(device), torch.cuda.Stream(device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            warmup(self.batches)
        current.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.sums = capture(self.batches)

    def copy(self, batches):
        for (x0, d0), (x, d) in zip(self.batches, batches, strict=True):
            x0.copy_(x)
            if d0 is not None:
                d0.copy_(d)

    def __call__(self, batches):
        self.copy(batches)
        self.graph.replay()
        return self.sums


class Trainer:
    def __init__(self, p, train, valid, *, rank, size, device, seed, diagnostic_every=0):
        if len(train.ids) <= p.seq:
            raise ValueError('Training corpus cannot supply one complete window')
        if diagnostic_every < 0 or (diagnostic_every and p.graph != 'eager'):
            raise ValueError('Heavy diagnostics require eager training and a nonnegative interval')
        if p.graph != 'eager' and (device.type != 'cuda' or p.has_aux or p.batch_schedule != 'fixed'
                                    or p.variant != 'dense'):
            raise ValueError('CUDA graphs require CUDA, fixed dense shapes and no auxiliary head')
        self.diagnostic_every = diagnostic_every
        self.p, self.train, self.valid = p, train, valid
        self.rank, self.size, self.device = rank, size, device
        if device.type == 'cuda':
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        self.model = Model(p, device, seed=seed)
        self.reducer = GradientReducer(self.model.params, sharded=p.sharded, overlap=p.overlap and p.graph == 'eager')
        self.optim = Optimizer(self.reducer.owned, p)
        self.sampler = SlotSampler(len(train.ids), p.seq, seed=seed)
        self.average = WeightAverage(p.average, self.model.params, p.tokens_per_update)
        self.graph = None
        # Distributed full mode replays compute and commit separately. Keep NCCL
        # gradient reduction and parameter publication on the eager path.
        self._capture_reducer = p.graph == 'full' and self.reducer.world_size == 1
        self.graph_lr = torch.zeros((), dtype=torch.float32, device=device) if p.graph != 'eager' else None
        self.step_count = self.tokens = 0
        self.history = []
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='a3-data')
        self._next = None
        self.last_gradient = None

    def close(self):
        self._discard_prefetch()
        self.reducer.close()
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _discard_prefetch(self):
        if self._next is not None:
            for future in self._next[2]:
                future.cancel()
            self._next = None

    def _prefetch(self, accum, start=None):
        start = self.sampler if start is None else start
        speculative = SlotSampler(len(self.train.ids), self.p.seq, seed=start.seed, cursor=start.cursor)
        speculative._cached_epoch, speculative._order = start._cached_epoch, start._order
        offsets = [speculative.take(self.rank, self.size, self.p.microbatch) for _ in range(accum)]
        self._next = (accum, speculative, [self.pool.submit(_host_batch, self.train, ids, self.p,
                      self.device.type == 'cuda', training=True) for ids in offsets])

    def _take(self, accum):
        if self._next is None or self._next[0] != accum:
            self._discard_prefetch()
            self._prefetch(accum)
        _, trial_sampler, loads = self._next
        self._next = None
        return trial_sampler, loads

    def update(self, *, lr, accum, progress, completion_progress=None):
        p = self.p
        if not math.isfinite(lr) or lr < 0 or not math.isfinite(progress) or accum <= 0:
            raise ValueError('Invalid LR, progress or accumulation count')
        diagnostic = (self.rank == 0 and self.diagnostic_every > 0
                      and (self.step_count + 1) % self.diagnostic_every == 0)
        local_tokens = p.seq * p.microbatch * accum
        denominator = local_tokens * self.size
        trial_sampler, loads = self._take(accum)
        error = None
        try:
            ready = [future.result() for future in loads]
        except (OSError, ValueError, IndexError) as exc:
            error = exc
            for future in loads:
                future.cancel()
        aux_tokens = sum(b[2] for b in ready) if error is None and p.has_aux else 0
        aux_count, rejected = _sum(torch.tensor((aux_tokens, int(error is not None)),
                                               dtype=torch.int64, device=self.device)).tolist()
        if rejected:
            raise ValueError('Training batch rejected on at least one rank') from error
        scaling_probe = diagnostic and (p.mup or p.completep)
        if scaling_probe:
            probe_ids, probe_docs = _to_device(ready[-1], self.device)
            probe_ids = probe_ids[:1, :min(p.seq, 8)]
            probe_docs = probe_docs[:1, :probe_ids.shape[1]] if probe_docs is not None else None
            old_logits = self._sample_logits(probe_ids, probe_docs)
            old_weights = {name: rec.tensor.detach().view(-1)[:64].clone() for name, rec in self.model.params.items()}
        self._prefetch(accum, trial_sampler)
        aux_factor = (p.mtp * denominator / aux_count * (1. - wsd_decay_progress(progress, p.schedule, p.wsd_start))
                      if aux_count else 0.)
        try:
            if p.graph != 'eager':
                batches = [_to_device(batch, self.device) for batch in ready]
                self.graph_lr.fill_(lr)
                sums, grads, norm = self._graph_prepare(batches, denominator)
            else:
                self.reducer.begin()
                sums = torch.zeros(3, dtype=torch.float64, device=self.device)
                for i, batch in enumerate(ready, 1):
                    if i == accum:
                        self.reducer.final_microbatch()
                        if diagnostic:
                            self.model.diagnostics = {}
                    sums.add_(self._backward(*_to_device(batch, self.device), aux_factor, batch[2]))
                grads, norm = self.reducer.finish(denominator)
            train_nll, used_aux, router = _sum(sums).tolist()
            grad_norm = norm.item()
            if not all(math.isfinite(v) for v in (train_nll, used_aux, router, grad_norm)):
                raise FloatingPointError('Nonfinite training loss or gradient')
        except (FloatingPointError, RuntimeError, ValueError):
            self._discard_prefetch()
            self.model.diagnostics = None
            raise
        if p.graph in ('optim', 'full'):
            self._captured_optimizer(grads, norm)
        else:
            self.optim.step(grads, lr, grad_norm)
        self.reducer.gather_parameters()
        self.sampler = trial_sampler
        self.step_count += 1
        self.tokens += denominator
        committed_progress = progress if completion_progress is None else completion_progress()
        self.average.after_update(denominator, committed_progress)
        self.last_gradient = (grad_norm, lr)
        row = {'loss': train_nll / denominator, 'main_loss': train_nll / denominator,
               'aux_loss': (used_aux + router) / denominator,
               'total_loss': (train_nll + used_aux + router) / denominator,
               'nll_sum': train_nll, 'count': denominator, 'tokens': self.tokens,
               'grad_norm': grad_norm, 'clip_scale': min(1., 1. / grad_norm) if grad_norm else 1.,
               'lr': lr, 'muon_lr': lr / p.lr * p.muon_lr if p.optimizer != 'adamw' else None,
               'microbatch': p.microbatch, 'accum': accum, 'progress': progress}
        row['committed_progress'] = committed_progress
        if diagnostic:
            row['diagnostics'] = {k: v.tolist() if isinstance(v, torch.Tensor) else v
                                  for k, v in self.model.diagnostics.items()}
            if scaling_probe:
                row['diagnostics']['logit_delta_rms'] = (self._sample_logits(probe_ids, probe_docs) - old_logits).square().mean().sqrt().item()
                row['diagnostics']['sampled_parameter_update_rms'] = {
                    k: (self.model.params[k].tensor.detach().view(-1)[:64] - v).square().mean().sqrt().item()
                    for k, v in old_weights.items()
                }
            if p.init != 'control':
                row['diagnostics']['first_layer_gradient_rms'] = {
                    k: g.detach().float().square().mean().sqrt().item() for k, g in grads.items()
                    if k.startswith('layers.0.') or k == 'embedding'
                }
            self.model.diagnostics = None
        return row

    @torch.no_grad()
    def _sample_logits(self, ids, docs):
        saved, self.model.diagnostics = self.model.diagnostics, None
        try:
            h, _ = self.model.hidden(ids, docs)
            return self.model.logits(h)[..., :64].float().contiguous()
        finally:
            self.model.diagnostics = saved

    def _backward(self, ids, docs, aux_factor, aux_count=None):
        main, auxiliary_sum, _, router = self.model.losses(
            ids, docs, training=True, aux_count=aux_count, _validated_ids=True)
        total = main.sum()
        aux = auxiliary_sum * aux_factor
        route = router * main.numel()
        (total + aux + route).backward()
        return torch.stack((main.detach().sum(dtype=torch.float64), aux.detach().double(), route.detach().double()))

    def _graph_prepare(self, batches, denominator):
        def compute(items):
            self.reducer.begin()
            sums = torch.zeros(3, dtype=torch.float64, device=self.device)
            for x, d in items:
                sums.add_(self._backward(x, d, 0.0))
            return sums

        def capture(items):
            sums = compute(items)
            return (sums, *self.reducer.finish(denominator)) if self._capture_reducer else sums

        if self.graph is None:
            if self._capture_reducer:
                self.reducer.warmup()
            self.graph = GraphUpdate(self.p.graph, self.device, batches, compute, capture)
        output = self.graph(batches)
        return output if self._capture_reducer else (output, *self.reducer.finish(denominator))

    def _captured_optimizer(self, grads, norm):
        # Full mode can reuse backward-graph gradient buffers. Eager finish
        # still produces a fresh norm scalar on each update.
        static = getattr(self, '_optimizer_graph', None)
        if static is None:
            self.optim.warmup()
            settled = grads if self.p.graph == 'full' else {name: torch.empty_like(grad) for name, grad in grads.items()}
            fixed_norm = norm if self._capture_reducer else torch.empty_like(norm)
            graph = torch.cuda.CUDAGraph()
            # Optimizer states are allocated by construction. Triton compile,
            # if required, is handled by the optimizer's explicit warmup.
            with torch.cuda.graph(graph):
                self.optim.step(settled, self.graph_lr, fixed_norm)
            static = self._optimizer_graph = (graph, settled, fixed_norm)
        graph, settled, fixed_norm = static
        for name, gradient in grads.items():
            # An unused leaf can receive a fresh synthetic gradient.
            if settled[name] is not gradient:
                settled[name].copy_(gradient)
        if not self._capture_reducer:
            fixed_norm.copy_(norm)
        graph.replay()

    def state_dict(self, clock, wandb_id, next_validation, timing):
        return {
            'step': self.step_count, 'tokens': self.tokens, 'cursor': self.sampler.cursor, 'epoch': self.sampler.epoch,
            'raw': {name: rec.tensor.detach() for name, rec in self.reducer.owned.items()},
            'optimizer': self.optim.state_dict(), 'average': self.average.state_dict(), 'validation': self.history,
            'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None,
            'clock': clock.state_dict(), 'wandb_id': wandb_id, 'next_validation': next_validation, 'timing': timing,
            'last_gradient': self.last_gradient,
        }

    @torch.no_grad()
    def load_state_dict(self, state):
        error = None
        try:
            if state['raw'].keys() != self.reducer.owned.keys():
                raise ValueError('Checkpoint parameter owner mismatch')
            for name, param in self.reducer.owned.items():
                raw = state['raw'][name]
                if (not isinstance(raw, torch.Tensor) or raw.is_meta or raw.layout != torch.strided
                        or raw.shape != param.tensor.shape or raw.dtype != param.tensor.dtype):
                    raise ValueError(f'Invalid checkpoint raw parameter for {name}')
            self.optim.validate_state_dict(state['optimizer'])
            self.average.validate_state_dict(state['average'])
            step, tokens, cursor, epoch = (state[k] for k in ('step', 'tokens', 'cursor', 'epoch'))
            if (any(type(v) is not int or v < 0 for v in (step, tokens, cursor, epoch))
                    or cursor // self.sampler.n != epoch or tokens != cursor * self.p.seq
                    or state['optimizer']['step'].item() != step):
                raise ValueError('Checkpoint sampler epoch/cursor or update count mismatch')
            torch.Generator().set_state(state['rng'])
            if self.device.type == 'cuda':
                torch.Generator(device=self.device).set_state(state['cuda_rng'])
            if not isinstance(state['validation'], list):
                raise ValueError('Checkpoint validation history must be a list')
            last_gradient = state['last_gradient']
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            error = str(exc)
        errors = _all_status(error, self.size)
        if any(errors):
            raise ValueError(f'Trainer checkpoint rejected: {errors}')
        self._discard_prefetch()
        for name, param in self.reducer.owned.items():
            param.tensor.copy_(state['raw'][name])
        self.reducer.gather_parameters()
        self.optim.load_state_dict(state['optimizer'])
        self.average.load_state_dict(state['average'])
        self.sampler.cursor = cursor
        self.step_count, self.tokens, self.history = step, tokens, list(state['validation'])
        self.last_gradient = last_gradient
        torch.set_rng_state(state['rng'])
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], self.device)


def _state_identity(settings, p, manifest, size, run):
    return {'preset': asdict(p), 'backend': settings['backend'], 'formal': settings['formal'], 'world_size': size,
            'seed': settings['seed'], 'assets': settings['asset_sha'], 'code': settings['code_sha'],
            'raw_tokens': manifest['sources'] if manifest else None, 'tokenizer': manifest['tokenizer_source'] if manifest else None,
            'run_id': run.name, 'validation': settings['validation'], 'time_mode': settings['time_mode'],
            'budget_seconds': settings['budget_seconds'], 'valid_every_seconds': settings['valid_every_seconds'],
            'diagnostic_every': settings['diagnostic_every']}


def _budget_action(elapsed, budget, due, estimates, *, can_validate, formal):
    step, valid, save = (estimates[k] for k in ('step', 'valid', 'save'))
    remaining = budget - elapsed
    if remaining <= 1.2 * (step + valid + save):
        return ('validate', True) if can_validate and remaining >= valid + save else ('stop',)
    if can_validate and elapsed >= due:
        if remaining < valid + (save if formal else 0.) + 1.2 * (step + valid + save):
            return ('validate', True)
        return ('validate', False)
    return ('update',)


def _formal_storage_bytes(p):
    from ..matrix import estimate

    model = estimate(p)
    weights = model['fp32_master_bytes_per_rank']
    averaged = {'ema': 1, 'tail_ema': 1, 'lawa': 4, 'tail_lawa': 4}.get(p.average, 0)
    # Replicated weights plus optimizer and averaging state on both ranks; while
    # publishing, the new checkpoint coexists with two committed generations.
    shards = 2 * ((1 + averaged) * weights + model['adam_moments_bytes_per_rank'])
    return math.ceil(3 * shards * 1.05) + (1 << 30)


def _formal_workspace(rank, run, p, settings):
    admission = None
    if rank == 0:
        try:
            needed = _formal_storage_bytes(p)
            if shutil.disk_usage(run).free < needed:
                raise ValueError(f'Formal training needs at least {needed} free bytes for checkpoints and logs')
            entity, url = verify_wandb_run(settings['wandb_verified_run'], project=settings['wandb_project'],
                                           entity=settings['wandb_entity'])
            admission = (entity, url, None)
        except Exception as exc:
            admission = (None, None, f'{type(exc).__name__}: {exc}')
    entity, url, error = _rank_choice(admission, rank)
    if error is not None:
        raise ValueError(f'Formal preflight failed: {error}')
    return entity, url


def _cuda_runtime(device):
    if device.type != 'cuda':
        return None
    matmul = torch.backends.cuda.matmul
    return {'cuda': torch.version.cuda, 'nccl': torch.cuda.nccl.version(),
            'allow_tf32': matmul.allow_tf32,
            'allow_bf16_reduced_precision_reduction': matmul.allow_bf16_reduced_precision_reduction,
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'attention': 'triton_flash', 'device': torch.cuda.get_device_name(device)}


def train_rank(rank, size, settings, device):
    p = Preset(**settings['preset'])
    run = Path(settings['run'])
    formal = settings['formal']
    if formal and (size != 2 or settings['backend'] != 'nccl' or p.seq != SEQ):
        raise ValueError('Formal training requires two assigned NCCL ranks and length 4096')
    entity = settings['wandb_entity']
    verified_url = None
    provider = settings['logger']
    if formal:
        entity, verified_url = _formal_workspace(rank, run, p, settings)
    budget, interval = settings['budget_seconds'], settings['valid_every_seconds']
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    manifest = settings['manifest']
    if manifest is None:
        train, valid = (TinyCorpus(p, split) for split in ('train', 'valid'))
    else:
        train, valid = (Corpus(settings['data'], name, manifest) for name in ('train', 'valid'))
        if settings['validation'] == 'tiny':
            valid.offsets = valid.offsets[:6]
    identity = _state_identity(settings, p, manifest, size, run)
    ckpt = Checkpoints(run, identity)
    state = ckpt.load(settings['resume']) if settings['resume'] else None
    clock = TrainingClock(settings['entry_wall'], settings['entry_monotonic'], state['clock'] if state else None)
    trainer = Trainer(p, train, valid, rank=rank, size=size, device=device, seed=settings['seed'],
                      diagnostic_every=settings['diagnostic_every'])
    writer = None
    try:
        if state:
            trainer.load_state_dict(state)
        due = state['next_validation'] if state else interval
        timing = dict(state['timing']) if state else {'step': 0., 'valid': settings['validation_reserve_seconds'],
                                                     'save': settings['checkpoint_reserve_seconds']}
        totals = {'train': 0., 'validation': 0., 'save': 0.}
        cold_start = _rank_choice((clock.elapsed() - clock.floor) if rank == 0 else None, rank)
        init_error = None
        if rank == 0:
            try:
                swanlab = provider == 'swanlab'
                writer = init_tracking(run, config=identity, provider=provider, required=formal,
                                       project=settings['swanlab_project'] if swanlab else settings['wandb_project'],
                                       owner=settings['swanlab_workspace'] if swanlab else entity,
                                       run_id=state['wandb_id'] if state else None)
            except Exception as exc:
                if not formal:
                    raise
                init_error = f'{type(exc).__name__}: {exc}'
        if formal and (error := _rank_choice(init_error, rank)):
            raise ValueError(f'Cloud logger startup failed: {error}')
        if rank == 0:
            if state:
                log_resume_metrics(writer, trainer.step_count, clock.elapsed(), parent_validation=trainer.history,
                                   checkpoint=settings['resume'])
            atomic_json(run / 'run.json', {**identity, 'environment': environment(), 'start_utc': clock.start_utc,
                        'dp_reduction': trainer.reducer.backend, 'preset_source': settings['preset_source'],
                        'cuda_runtime': _cuda_runtime(device), 'wandb_preflight_url': verified_url,
                        'cuda_devices': settings.get('cuda_devices'),
                        'legacy_preset_defaults': settings['legacy_preset_defaults'],
                        'branch_id': writer['branch_id'],
                        'tracking': {k: writer[k] for k in ('provider', 'run_id', 'url', 'project', 'owner')},
                        'wandb': {'run_id': writer['run_id'], 'project': settings['wandb_project'], 'entity': entity,
                                  'url': writer['url'] if provider == 'wandb' else None}})
        wandb_id = _rank_choice(writer['run_id'] if writer else None, rank)
        cap = None if budget is not None else trainer.step_count + settings['steps']
        published_step = trainer.step_count if state else None
        terminal_validation_step = terminal_checkpoint_step = None
        saw_terminal = False
        # Only tail averaging needs the same wall-clock activation decision on both ranks.
        tail_clock = budget is not None and p.average in ('tail_ema', 'tail_lawa')

        def progress_at_completion():
            return _rank_choice(clock.elapsed() / budget if rank == 0 else None, rank)

        while True:
            if rank == 0:
                elapsed = clock.elapsed()
                progress = (elapsed / budget if budget is not None else min(1., (trainer.step_count + 1) / 100))
                fresh = trainer.step_count > 0 and (not trainer.history or trainer.history[-1]['step'] != trainer.step_count)
                if cap is None:
                    action = _budget_action(elapsed, budget, due, timing, can_validate=fresh, formal=formal)
                else:
                    action = ('validate', True) if trainer.step_count >= cap else ('update',)
                if action[0] == 'update':
                    action = ('update', p.lr * lr_ratio(progress, p.schedule, p.wsd_start), accum_at(p, progress), progress)
            else:
                action = None
            action = _rank_choice(action, rank)
            if action[0] == 'stop':
                break
            begin = time.monotonic()
            if action[0] == 'validate':
                terminal = action[1]
                saw_terminal |= terminal
                row = validate(trainer.model, valid, trainer.average, trainer.step_count, rank, size, device)
                timing['valid'] = _max_seconds(time.monotonic() - begin, device)
                totals['validation'] += timing['valid']
                elapsed = _rank_choice(clock.elapsed() if rank == 0 else None, rank)
                timely = budget is None or elapsed <= budget
                if terminal and timely:
                    terminal_validation_step = trainer.step_count
                grad_norm, prev_lr = trainer.last_gradient or (None, None)
                row.update(formal=formal and timely, timely=timely, terminal=terminal, tokens=trainer.tokens,
                           lr=prev_lr, grad_norm=grad_norm, step=trainer.step_count, elapsed_seconds=elapsed,
                           validation_seconds=timing['valid'])
                if settings['validation'] == 'official' and (
                    row['shape'] != [VALID_NUM, SEQ] or row['rank_shapes'] != [[128, SEQ]] * 2
                ):
                    raise ValueError('Wrong official validation shape')
                trainer.history.append(row)
                if rank == 0:
                    meta = {k: v for k, v in row.items() if k not in ('step', 'elapsed_seconds')}
                    log_validation_metrics(writer, trainer.step_count, elapsed, **meta)
                if due is not None and due <= elapsed:
                    due += (math.floor((elapsed - due) / interval) + 1) * interval
                # Check again after logging, using the actual validation end.
                if timely and (formal or terminal):
                    can_save = _rank_choice(
                        (budget is None or clock.elapsed() + timing['save'] <= budget) if rank == 0 else None, rank)
                    if can_save:
                        begin = time.monotonic()
                        ckpt.save(trainer.step_count, trainer.state_dict(clock, wandb_id, due, timing))
                        timing['save'] = _max_seconds(time.monotonic() - begin, device)
                        totals['save'] += timing['save']
                        published_step = trainer.step_count
                        if terminal and _rank_choice(
                            (budget is None or clock.elapsed() <= budget) if rank == 0 else None, rank
                        ):
                            terminal_checkpoint_step = published_step
                if terminal or not timely:
                    break
            else:
                _, lr, accum, progress = action
                row = trainer.update(lr=lr, accum=accum, progress=progress,
                                     completion_progress=progress_at_completion if tail_clock else None)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                timing['step'] = _max_seconds(time.monotonic() - begin, device)
                totals['train'] += timing['step']
                if rank == 0:
                    if device.type == 'cuda':
                        row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                    elapsed = clock.elapsed()
                    if budget is not None and not tail_clock:
                        row['committed_progress'] = elapsed / budget
                    log_training_metrics(writer, trainer.step_count, elapsed, step_seconds=timing['step'], **row)
        memory = _all_status((torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))
                             if device.type == 'cuda' else (None, None), size)
        if rank == 0:
            if terminal_checkpoint_step is not None:
                status = 'complete'
            elif saw_terminal or (trainer.step_count and published_step != trainer.step_count and formal):
                status = 'incomplete_final_checkpoint'
            else:
                status = 'incomplete_validation'
            score = last8(trainer.history) if formal and status == 'complete' else None
            atomic_json(run / 'result.json', {'steps': trainer.step_count, 'tokens': trainer.tokens,
                        'elapsed_seconds': clock.elapsed(), 'formal': formal, 'last8': score, 'status': status,
                        'terminal_validation_step': terminal_validation_step, 'terminal_checkpoint_step': terminal_checkpoint_step,
                        'published_checkpoint_step': published_step, 'validation_count': sum(r.get('timely', True) for r in trainer.history),
                        'peak_allocated_bytes_by_rank': [r[0] for r in memory], 'peak_reserved_bytes_by_rank': [r[1] for r in memory],
                        'timing_seconds': {**totals, 'cold_start': cold_start, 'last_step': timing['step'],
                                           'last_validation': timing['valid'], 'last_save': timing['save']},
                        'branch_id': writer['branch_id'],
                        'score_status': ('verified_history' if score is not None else 'insufficient_eight_points')
                                        if formal and status == 'complete' else status,
                        'validation': trainer.history,
                        'tracking': {'provider': provider, 'run_id': wandb_id, 'url': writer['url']},
                        'wandb': {'run_id': wandb_id, 'url': writer['url'] if provider == 'wandb' else None}})
    finally:
        trainer.close()
        finish_tracking(writer)


def _spawn_train(rank, settings):
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    with parallel_group(rank, 2, settings['backend']) as device:
        train_rank(rank, 2, settings, device)


def training_plan(p, *, backend, validation='tiny', formal=False, steps=None, budget_seconds=None,
                  valid_every_seconds=None, validation_reserve_seconds=None, checkpoint_reserve_seconds=None,
                  diagnostic_every=0, tiny_data=False, logger=DEFAULT_LOGGER, resume=None, **_):
    if logger not in LOGGERS:
        raise ValueError(f'Unknown logging provider: {logger}')
    overrides = (budget_seconds, valid_every_seconds, validation_reserve_seconds, checkpoint_reserve_seconds)
    if formal:
        if steps is not None or any(value is not None for value in overrides):
            raise ValueError('Formal training has a fixed 28800-second budget and 900-second validation interval')
        if resume is not None:
            raise ValueError('Formal training must start from scratch without --resume')
        if validation != 'official' or tiny_data or backend != 'nccl' or logger == 'local':
            raise ValueError('Formal training needs OWT, official validation, NCCL, and a cloud logger')
        budget_seconds, valid_every_seconds = BUDGET_SECONDS, VALID_EVERY
    elif budget_seconds is not None:
        if steps is not None:
            raise ValueError('Explicit budget and step count are mutually exclusive')
        if valid_every_seconds is None:
            valid_every_seconds = min(budget_seconds, 240)
    elif any(value is not None for value in overrides[1:]):
        raise ValueError('Validation cadence and reserve overrides require an explicit budget')
    else:
        steps = 2 if steps is None else steps
        if steps <= 0:
            raise ValueError('Short training must run a positive number of updates')
    for measure in (budget_seconds, valid_every_seconds, validation_reserve_seconds, checkpoint_reserve_seconds):
        if measure is not None and (not math.isfinite(measure) or measure <= 0):
            raise ValueError('Budget, interval and reserves must be finite and positive')
    if tiny_data and not 1 <= p.seq < TinyCorpus.length:
        raise ValueError('Tiny corpus cannot supply one complete window')
    if validation == 'official' and (tiny_data or p.seq != SEQ):
        raise ValueError('Official validation requires OWT and length 4096')
    if not tiny_data and p.vocab != 32000:
        raise ValueError('OWT training requires the 32000-token vocabulary')
    if diagnostic_every < 0 or (diagnostic_every and p.graph != 'eager'):
        raise ValueError('Heavy diagnostics require eager training and a nonnegative interval')
    if p.graph != 'eager' and (backend != 'nccl' or p.has_aux or p.batch_schedule != 'fixed' or p.variant != 'dense'):
        raise ValueError('CUDA graphs require NCCL, fixed dense shapes and no auxiliary head')
    windows = VALID_NUM if validation == 'official' else min(6, (TinyCorpus.length - 1) // p.seq) if tiny_data else 6
    return {'steps': steps, 'budget_seconds': budget_seconds, 'valid_every_seconds': valid_every_seconds,
            'validation_windows': windows, 'validation_targets': windows * p.seq,
            'validation_reserve_seconds': validation_reserve_seconds or (180. if formal else 30.),
            'checkpoint_reserve_seconds': checkpoint_reserve_seconds or (120. if formal else 20.),
            'time_mode': 'wallclock' if budget_seconds is not None else 'step', 'diagnostic_every': diagnostic_every,
            'logger': logger}


@contextmanager
def _formal_deadline(entry_wall, entry_monotonic):
    seconds = min(entry_wall + BUDGET_SECONDS - time.time(), entry_monotonic + BUDGET_SECONDS - time.monotonic())
    if seconds <= 0:
        raise ValueError('Formal training deadline expired before launch')
    previous = signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def launch_train(p, *, data, run, backend, formal=False, resume=None, tiny_data=False, validation='tiny',
                 logger=DEFAULT_LOGGER, swanlab_project=DEFAULT_PROJECT, swanlab_workspace=None,
                 wandb_project=DEFAULT_PROJECT, wandb_entity=None, seed=336, entry_clock=None,
                 preset_source=None, legacy_preset_defaults=None, wandb_verified_run=None, **timing_options):
    plan = training_plan(p, backend=backend, validation=validation, formal=formal, tiny_data=tiny_data,
                         logger=logger, resume=resume, **timing_options)
    if formal and not wandb_verified_run:
        raise ValueError('Formal training requires --wandb-verified-run before launch')
    entry_wall, entry_monotonic = entry_clock or (time.time(), time.monotonic())
    inherited = tuple(os.environ.get(k) for k in ('A3_SLOT_START_UTC', 'A3_SLOT_START_MONOTONIC'))
    if plan['budget_seconds'] is not None and not formal and any(v is not None for v in inherited):
        if not all(v is not None and math.isfinite(float(v)) for v in inherited):
            raise ValueError('Inherited slot start requires finite UTC and monotonic timestamps')
        entry_wall, entry_monotonic = map(float, inherited)
    with _formal_deadline(entry_wall, entry_monotonic) if formal else nullcontext():
        rank = int(os.environ.get('RANK', '0'))
        devices = None
        if backend == 'nccl':
            from ..gpu_ready import require_allocated_a100

            devices = require_allocated_a100()
            if int(os.environ.get('WORLD_SIZE', '0')) != 2:
                raise ValueError('CUDA training needs two torchrun ranks')
        run, data = Path(run).resolve(), Path(data).resolve()
        if data.name != 'owt' and not (data / 'manifest.json').is_file():
            data /= 'owt'
        manifest = None if tiny_data else verify_manifest(data)
        if rank == 0:
            if resume is not None and not run.is_dir():
                raise ValueError('Resume must use the published run directory')
            if resume is None:
                run.mkdir(parents=True, mode=0o700, exist_ok=False)
        settings = {**plan, 'run': str(run), 'preset': asdict(p), 'data': str(data), 'backend': backend, 'seed': seed,
                    'formal': formal, 'resume': str(resume) if resume else None, 'cuda_devices': devices,
                    'preset_source': preset_source, 'legacy_preset_defaults': legacy_preset_defaults or {},
                    'manifest': manifest, 'asset_sha': sha256(data / 'manifest.json') if manifest else 'tiny-generated-v1',
                    'code_sha': code_identity(), 'validation': validation,
                    'swanlab_project': swanlab_project, 'swanlab_workspace': swanlab_workspace,
                    'wandb_project': wandb_project, 'wandb_entity': wandb_entity,
                    'wandb_verified_run': wandb_verified_run,
                    'entry_wall': entry_wall, 'entry_monotonic': entry_monotonic}
        if 'RANK' in os.environ:
            size = int(os.environ['WORLD_SIZE'])
            with parallel_group(rank, size, backend) as device:
                train_rank(rank, size, settings, device)
        else:
            spawn_parallel(_spawn_train, args=(settings,))
    return run / 'result.json'
