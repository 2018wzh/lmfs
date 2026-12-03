import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ..assets import atomic_json, environment, sha256
from ..owt import Corpus, SEQ, VALID_NUM, SlotSampler, document_ids, verify_manifest
from ..parallel.workers import parallel_group
from ..presets import FORMAL_PRESETS, Preset
from ..wandb_config import finish_wandb, init_wandb, log_training_metrics, log_validation_metrics
from .checkpoint import Checkpoints, code_identity
from .distributed import GradientReducer
from .model import Model
from .optim import Optimizer
from .schedule import BUDGET_SECONDS, VALID_EVERY, TrainingClock, WeightAverage, accum_at, last8, lr_ratio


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

    def __init__(self, preset, split):
        rng = np.random.Generator(np.random.PCG64(123 if split == 'train' else 321))
        self.ids = rng.integers(1, preset.vocab, 421, dtype=np.uint16)
        self.eos = np.arange(3, len(self.ids), 7, dtype=np.int64)
        self.ids[self.eos] = 0
        self.offsets = (np.arange(6) * preset.seq) if split == 'valid' else None

    def batch(self, offsets, seq, *, docs=False):
        ids = np.stack([self.ids[start:start + seq + 1] for start in offsets]).astype(np.int64)
        document = np.stack([document_ids(self.eos, start, start + seq + 1) for start in offsets]) if docs else None
        return ids, document


def _host_batch(corpus, offsets, p, pin, *, training):
    ids, docs = corpus.batch(offsets, p.seq, docs=p.doc or (training and (p.mtp > 0 or p.mtp_head)))
    count = 0
    if training and p.mtp:
        count = int((docs[:, :-2] == docs[:, 2:]).sum()) if docs is not None else len(ids) * (p.seq - 1)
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
    with average.validation_weights():
        for i in range(0, len(slots), p.microbatch):
            batch = _host_batch(corpus, slots[i:i + p.microbatch], p, device.type == 'cuda', training=False)
            ids, docs = _to_device(batch, device)
            main, _, _, _ = model.losses(ids, docs, training=False)
            nll.add_(main.sum(dtype=torch.float64))
            count.add_(main.numel())
    total, actual = _sum(nll).item(), _sum(count).item()
    expected = len(corpus.offsets) * p.seq
    if actual != expected or not math.isfinite(total):
        raise ValueError(f'Invalid validation NLL/count: {total}/{actual} (expected {expected})')
    return {'loss': total / actual, 'nll_sum': total, 'count': actual, 'shape': [len(corpus.offsets), p.seq],
            'rank_shapes': [[len(corpus.offsets[i::size]), p.seq] for i in range(size)], 'weight_source': p.average}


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
    def __init__(self, p, train, valid, *, rank, size, device, seed):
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
        self.graph_lr = torch.zeros((), dtype=torch.float32, device=device) if p.graph != 'eager' else None
        self.step_count = self.tokens = 0
        self.history = []
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='a3-data')
        self._next = None
        self.last_gradient = None

    def close(self):
        self.reducer.close()
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _prefetch(self, accum):
        # The speculative sampler is separate from checkpointed progress. A
        # prefetched update can be discarded if an elapsed-time batch rule flips.
        speculative = SlotSampler(len(self.train.ids), self.p.seq, seed=self.sampler.seed, cursor=self.sampler.cursor)
        speculative._cached_epoch, speculative._order = self.sampler._cached_epoch, self.sampler._order
        offsets = [speculative.take(self.rank, self.size, self.p.microbatch) for _ in range(accum)]
        self._next = (accum, speculative, [self.pool.submit(_host_batch, self.train, ids, self.p,
                      self.device.type == 'cuda', training=True) for ids in offsets])

    def _take(self, accum):
        if self._next is None or self._next[0] != accum:
            if self._next is not None:
                for f in self._next[2]:
                    f.cancel()
            self._prefetch(accum)
        _, self.sampler, loads = self._next
        self._next = None
        return loads

    def update(self, *, lr, accum, progress):
        p = self.p
        diagnostic = self.rank == 0 and (p.v1 or p.value_embedding or p.x0 or p.unet or p.qk or p.mup or p.completep
                                         or (p.init != 'control' and self.step_count == 0))
        if diagnostic:
            self.model.diagnostics = {}
        local_tokens = p.seq * p.microbatch * accum
        denominator = local_tokens * self.size
        loads = self._take(accum)
        # Collect auxiliary denominators before backward. Dense/no-MTP runs
        # need not wait for later host reads before launching the first batch.
        ready = [f.result() for f in loads] if p.mtp or p.graph != 'eager' else None
        scaling_probe = diagnostic and (p.mup or p.completep) and p.graph == 'eager'
        if scaling_probe:
            probe_batch = ready[0] if ready is not None else loads[0].result()
            probe_ids, probe_docs = _to_device(probe_batch, self.device)
            probe_ids = probe_ids[:1, :min(p.seq, 8)]
            probe_docs = probe_docs[:1, :probe_ids.shape[1]] if probe_docs is not None else None
            old_logits = self._sample_logits(probe_ids, probe_docs)
            old_weights = {name: rec.tensor.detach().view(-1)[:64].clone() for name, rec in self.model.params.items()}
        self._prefetch(accum)
        aux_factor = 0.0
        if p.mtp:
            aux_count = _sum(torch.tensor(sum(b[2] for b in ready), dtype=torch.int64, device=self.device)).item()
            if aux_count:
                aux_factor = p.mtp * denominator / aux_count
                if p.schedule.startswith('wsd') and progress > 0.6:
                    aux_factor *= max(0, (1.0 - progress) / 0.4)
        if p.graph != 'eager':
            if p.mtp or p.batch_schedule != 'fixed' or p.variant != 'dense':
                raise ValueError('CUDA graph variants require fixed dense shapes and loss')
            batches = [_to_device(batch, self.device) for batch in ready]
            self.graph_lr.fill_(lr)
            sums, norm = self._graph_update(batches, denominator)
        else:
            self.reducer.begin()
            sums = torch.zeros(3, dtype=torch.float64, device=self.device)
            for i in range(accum):
                batch = ready[i] if ready is not None else loads[i].result()
                if i + 1 == accum:
                    self.reducer.final_microbatch()
                values = self._backward(*_to_device(batch, self.device), aux_factor)
                sums.add_(values)
            grads, norm = self.reducer.finish(denominator)
            self.optim.step(grads, lr, norm)
            self.reducer.gather_parameters()
        self.average.after_update(denominator)
        self.step_count += 1
        self.tokens += denominator
        train_nll, used_aux, router = _sum(sums).tolist()
        grad_norm = norm.item()
        if not all(math.isfinite(v) for v in (train_nll, used_aux, router, grad_norm)):
            raise FloatingPointError('Nonfinite training loss or gradient')
        self.last_gradient = (grad_norm, lr)
        row = {'loss': train_nll / denominator, 'main_loss': train_nll / denominator,
               'aux_loss': (used_aux + router) / denominator,
               'total_loss': (train_nll + used_aux + router) / denominator,
               'nll_sum': train_nll, 'count': denominator, 'tokens': self.tokens,
               'grad_norm': grad_norm, 'lr': lr, 'microbatch': p.microbatch, 'accum': accum}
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

    def _backward(self, ids, docs, aux_factor):
        main, auxiliary_sum, _, router = self.model.losses(ids, docs, training=True)
        total = main.sum()
        aux = auxiliary_sum * aux_factor
        route = router * main.numel()
        (total + aux + route).backward()
        return torch.stack((main.detach().sum(dtype=torch.float64), aux.detach().double(), route.detach().double()))

    def _graph_update(self, batches, denominator):
        mode = self.p.graph

        def compute(items):
            self.reducer.begin()
            sums = torch.zeros(3, dtype=torch.float64, device=self.device)
            for x, d in items:
                sums.add_(self._backward(x, d, 0.0))
            return sums

        def capture(items):
            sums = compute(items)
            if mode == 'full':
                grads, norm = self.reducer.finish(denominator)
                self.optim.step(grads, self.graph_lr, norm)
                self.reducer.gather_parameters()
                return sums, norm
            if mode == 'optim':
                if self.size != 1:
                    return sums  # local optimizer is captured after the eager collective
                grads, norm = self.reducer.finish(denominator)
                self.optim.step(grads, self.graph_lr, norm)
                return sums, norm
            return sums

        if self.graph is None:
            if mode in ('full', 'optim'):
                self.optim.warmup()
            self.graph = GraphUpdate(mode, self.device, batches, compute, capture)
        output = self.graph(batches)
        if mode == 'full' or (mode == 'optim' and self.size == 1):
            return output
        grads, norm = self.reducer.finish(denominator)
        if mode == 'optim':
            self._captured_optimizer(grads, norm)
        else:
            self.optim.step(grads, self.graph_lr, norm)
        self.reducer.gather_parameters()
        return output, norm

    def _captured_optimizer(self, grads, norm):
        static = getattr(self, '_optimizer_graph', None)
        if static is None:
            settled = {name: torch.empty_like(grad) for name, grad in grads.items()}
            fixed_norm = torch.empty_like(norm)
            graph = torch.cuda.CUDAGraph()
            # Optimizer states are allocated by construction. Triton compile,
            # if required, is handled by the optimizer's explicit warmup.
            for name, gradient in grads.items():
                settled[name].copy_(gradient)
            fixed_norm.copy_(norm)
            with torch.cuda.graph(graph):
                self.optim.step(settled, self.graph_lr, fixed_norm)
            static = self._optimizer_graph = (graph, settled, fixed_norm)
        graph, settled, fixed_norm = static
        for name, gradient in grads.items():
            settled[name].copy_(gradient)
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
        if set(state['raw']) != set(self.reducer.owned):
            raise ValueError('Checkpoint parameter owner mismatch')
        for name, param in self.reducer.owned.items():
            param.tensor.copy_(state['raw'][name])
        self.reducer.gather_parameters()
        self.optim.load_state_dict(state['optimizer'])
        self.average.load_state_dict(state['average'])
        self.sampler.cursor = state['cursor']
        if self.sampler.epoch != state['epoch']:
            raise ValueError('Checkpoint sampler epoch/cursor mismatch')
        self.step_count, self.tokens, self.history = state['step'], state['tokens'], state['validation']
        self.last_gradient = state['last_gradient']
        torch.set_rng_state(state['rng'])
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], self.device)


def _state_identity(settings, p, manifest, size, run):
    return {'preset': asdict(p), 'backend': settings['backend'], 'formal': settings['formal'], 'world_size': size,
            'seed': settings['seed'], 'assets': settings['asset_sha'], 'code': settings['code_sha'],
            'raw_tokens': manifest['sources'] if manifest else None, 'tokenizer': manifest['tokenizer_source'] if manifest else None,
            'run_id': run.name, 'validation': settings['validation'], 'time_mode': settings['time_mode']}


def train_rank(rank, size, settings, device):
    p = Preset(**settings['preset'])
    run = Path(settings['run'])
    formal = settings['formal']
    if formal and (size != 2 or settings['backend'] != 'nccl' or p.name not in FORMAL_PRESETS or p.seq != SEQ):
        raise ValueError('Formal training requires XL/2.7B, two assigned NCCL ranks, and length 4096')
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
    trainer = Trainer(p, train, valid, rank=rank, size=size, device=device, seed=settings['seed'])
    writer = None
    try:
        if state:
            trainer.load_state_dict(state)
        due = state['next_validation'] if state else VALID_EVERY
        timing = state['timing'] if state else {'step': 0.0, 'valid': 180.0, 'save': 120.0}
        if rank == 0:
            writer = init_wandb(run, config=identity, enabled=settings['wandb'], project=settings['wandb_project'],
                                entity=settings['wandb_entity'], run_id=state['wandb_id'] if state else None)
            atomic_json(run / 'run.json', {**identity, 'environment': environment(), 'start_utc': clock.start_utc,
                                          'dp_reduction': trainer.reducer.backend, 'wandb': {k: writer[k] for k in
                                          ('run_id', 'url', 'project', 'entity')}})
        wandb_id = _rank_choice(writer['run_id'] if writer else None, rank)
        cap = None if formal else trainer.step_count + settings['steps']
        last_step_saved = trainer.step_count
        while True:
            if rank == 0:
                elapsed = clock.elapsed()
                progress = elapsed / BUDGET_SECONDS if formal else min(1.0, (trainer.step_count + 1) / 100)
                fresh = trainer.step_count > 0 and (not trainer.history or trainer.history[-1]['step'] != trainer.step_count)
                enough = elapsed + timing['valid'] + timing['save'] <= BUDGET_SECONDS
                drain = elapsed + 1.2 * (timing['step'] + timing['valid'] + timing['save']) >= BUDGET_SECONDS
                done = (trainer.step_count >= cap) if cap is not None else drain
                if (fresh and (done or (formal and elapsed >= due)) and (enough or not formal)):
                    action = ('validate', done)
                elif done:
                    action = ('stop', elapsed + timing['save'] <= BUDGET_SECONDS)
                else:
                    action = ('update', p.lr * lr_ratio(progress, p.schedule), accum_at(p, progress), progress)
            else:
                action = None
            action = _rank_choice(action, rank)
            if action[0] == 'stop':
                if last_step_saved != trainer.step_count and action[1]:
                    ckpt.save(trainer.step_count, trainer.state_dict(clock, wandb_id, due, timing))
                break
            begin = time.monotonic()
            if action[0] == 'validate':
                row = validate(trainer.model, valid, trainer.average, trainer.step_count, rank, size, device)
                timing['valid'] = _max_seconds(time.monotonic() - begin, device)
                elapsed = _rank_choice(clock.elapsed() if rank == 0 else None, rank)
                grad_norm, prev_lr = trainer.last_gradient or (None, None)
                row.update(formal=formal, tokens=trainer.tokens, lr=prev_lr, grad_norm=grad_norm,
                           step=trainer.step_count, elapsed_seconds=elapsed, validation_seconds=timing['valid'])
                if formal and (row['shape'] != [VALID_NUM, SEQ] or row['rank_shapes'] != [[128, 4096]] * 2):
                    raise ValueError('Wrong formal validation shape')
                trainer.history.append(row)
                if rank == 0:
                    meta = {k: v for k, v in row.items() if k not in ('step', 'elapsed_seconds')}
                    log_validation_metrics(writer, trainer.step_count, elapsed, **meta)
                while due <= elapsed:
                    due += VALID_EVERY
                begin = time.monotonic()
                if not formal or elapsed + timing['save'] <= BUDGET_SECONDS:
                    ckpt.save(trainer.step_count, trainer.state_dict(clock, wandb_id, due, timing))
                    timing['save'] = _max_seconds(time.monotonic() - begin, device)
                    last_step_saved = trainer.step_count
                if action[1]:
                    break
            else:
                _, lr, accum, progress = action
                row = trainer.update(lr=lr, accum=accum, progress=progress)
                timing['step'] = _max_seconds(time.monotonic() - begin, device)
                if rank == 0:
                    if device.type == 'cuda':
                        row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                    log_training_metrics(writer, trainer.step_count, clock.elapsed(), step_seconds=timing['step'], **row)
        if rank == 0:
            score = last8(trainer.history) if formal else None
            atomic_json(run / 'result.json', {'steps': trainer.step_count, 'tokens': trainer.tokens,
                        'elapsed_seconds': clock.elapsed(), 'formal': formal, 'last8': score,
                        'score_status': ('verified_history' if score is not None else 'insufficient_eight_points') if formal else 'short_run',
                        'validation': trainer.history, 'wandb': {'run_id': wandb_id, 'url': writer['url']}})
    finally:
        trainer.close()
        finish_wandb(writer)


def _spawn_train(rank, settings):
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    with parallel_group(rank, 2, settings['backend']) as device:
        train_rank(rank, 2, settings, device)


def launch_train(p, *, data, run, backend, steps=2, formal=False, resume=None, tiny_data=False,
                 validation='tiny', wandb=False, wandb_project='lmfs-assignment3', wandb_entity=None, seed=336,
                 entry_clock=None):
    entry_wall, entry_monotonic = entry_clock or (time.time(), time.monotonic())
    rank = int(os.environ.get('RANK', '0'))
    if backend == 'nccl':
        from ..gpu_ready import require_allocated_a100

        require_allocated_a100()
        if int(os.environ.get('WORLD_SIZE', '0')) != 2:
            raise ValueError('CUDA training needs two torchrun ranks')
    if formal:
        if p.name not in FORMAL_PRESETS or validation != 'official' or tiny_data or backend != 'nccl' or not wandb:
            raise ValueError('Formal training needs XL/2.7B, OWT, official validation, NCCL, and W&B')
    elif steps <= 0:
        raise ValueError('Short training must run a positive number of updates')
    if backend == 'gloo' and p.graph != 'eager':
        raise ValueError('CUDA graph requires NCCL')
    run = Path(run).resolve()
    data = Path(data).resolve() / 'owt'
    if rank == 0:
        if resume is not None and not run.is_dir():
            raise ValueError('Resume must use the published run directory')
        if resume is None:
            run.mkdir(parents=True, mode=0o700, exist_ok=False)
    manifest = None if tiny_data else verify_manifest(data)
    if (manifest is None and validation == 'official') or (manifest is not None and p.vocab != manifest['vocab']):
        raise ValueError('Official validation or OWT training requires matching vocabulary and real assets')
    if validation == 'official' and p.seq != SEQ:
        raise ValueError('Official validation requires length 4096')
    settings = {'run': str(run), 'preset': asdict(p), 'data': str(data), 'backend': backend, 'seed': seed,
                'formal': formal, 'steps': steps, 'resume': str(resume) if resume else None,
                'manifest': manifest, 'asset_sha': sha256(data / 'manifest.json') if manifest else 'tiny-generated-v1',
                'code_sha': code_identity(), 'validation': validation, 'time_mode': 'wallclock' if formal else 'step',
                'wandb': wandb, 'wandb_project': wandb_project, 'wandb_entity': wandb_entity,
                'entry_wall': entry_wall, 'entry_monotonic': entry_monotonic}
    if 'RANK' in os.environ:
        size = int(os.environ['WORLD_SIZE'])
        with parallel_group(rank, size, backend) as device:
            train_rank(rank, size, settings, device)
    else:
        mp.spawn(_spawn_train, args=(settings,), nprocs=2)
    return run / 'result.json'
