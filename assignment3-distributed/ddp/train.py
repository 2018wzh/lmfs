import argparse
import json
import math
import os
import secrets
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist

from data import Corpus, SEQ, SlotSampler, VALID_NUM, atomic_json, sha256, verify_manifest
from model import Model, P
from optim import GradientReducer, Optimizer

BUDGET = 28_800
INTERVAL = 900
SEED = 337
DEVICES = ('GPU-53b9f119-a3bb-1a88-8331-74dfda019150', 'GPU-588d7303-6aaa-c227-7e07-a3a90561c9d7')
SOURCE_NAMES = ('attn.py', 'data.py', 'model.py', 'ops.py', 'optim.py', 'train.py')
TOKENS = 65536


def code_hashes():
    root = Path(__file__).resolve().parent
    return {name: sha256(root / name) for name in SOURCE_NAMES}


def choose(value):
    values = [value]
    dist.broadcast_object_list(values, src=0)
    return values[0]


def share_error(error):
    errors = [None, None]
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f'DDP ranks: {errors}')


def max_seconds(value, device):
    result = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(result, op=dist.ReduceOp.MAX)
    return result.item()


def rate_ratio(progress):
    if progress < .02:
        return progress / .02
    decay = min(1., max(0., (progress - P.wsd_start) / (1. - P.wsd_start)))
    return 1. - .9 * decay


def plan_action(elapsed, slot, fresh, step, valid, save):
    # Slots 1–31 open on cadence; slot 32 must leave time for the checkpoint.
    if elapsed >= BUDGET or elapsed >= (slot + 1) * INTERVAL:
        raise TimeoutError(f'Missed validation slot {slot}')
    if slot == 32:
        if elapsed < 31 * INTERVAL:
            return 'train'
        if BUDGET - elapsed <= 1.2 * (step + valid + save) + 10:
            if not fresh or BUDGET - elapsed <= valid + save:
                raise TimeoutError('Cannot complete terminal validation and checkpoint within the budget')
            return 'valid'
    elif fresh and elapsed >= slot * INTERVAL:
        return 'valid'
    return 'train'


def host_batch(corpus, offsets):
    ids, docs = corpus.batch(offsets, SEQ, docs=True)
    if ids.min() < 0 or ids.max() >= P.vocab:
        raise ValueError('Corpus token IDs outside vocabulary')
    return torch.from_numpy(ids).pin_memory(), torch.from_numpy(docs).pin_memory()


def device_batch(batch, device):
    ids, docs = batch
    return ids.to(device, non_blocking=True), docs.to(device, non_blocking=True)


class Trainer:
    def __init__(self, train, valid, rank, device):
        self.train, self.valid, self.rank, self.device = train, valid, rank, device
        self.model = Model(P, device, seed=SEED)
        self.reducer = GradientReducer(self.model.params, sharded=False, overlap=True)
        self.optimizer = Optimizer(self.reducer.owned, P)
        self.sampler = SlotSampler(len(train.ids), SEQ, seed=SEED)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='owt')
        self.pending = None
        self.step = 0

    def prefetch(self):
        slots = [self.sampler.take(self.rank, 2, P.microbatch) for _ in range(P.accum)]
        self.pending = [self.pool.submit(host_batch, self.train, offsets) for offsets in slots]

    def update(self, lr):
        if self.pending is None:
            self.prefetch()
        error = None
        try:
            batches = [f.result() for f in self.pending]
        except (OSError, ValueError, IndexError) as exc:
            error = exc
        rejected = torch.tensor(int(error is not None), dtype=torch.int64, device=self.device)
        dist.all_reduce(rejected)
        if rejected.item():
            raise ValueError('Training batch rejected on at least one rank') from error
        self.prefetch()
        self.reducer.begin()
        nll = torch.zeros((), dtype=torch.float64, device=self.device)
        for i, batch in enumerate(batches, 1):
            if i == P.accum:
                self.reducer.final_microbatch()
            main = self.model.loss(*device_batch(batch, self.device))
            main.sum().backward()
            nll.add_(main.detach().sum(dtype=torch.float64))
        grads, norm = self.reducer.finish(TOKENS)
        dist.all_reduce(nll)
        loss, grad_norm = nll.item() / TOKENS, norm.item()
        if not math.isfinite(loss) or not math.isfinite(grad_norm):
            raise FloatingPointError('Nonfinite train NLL or gradient norm')
        self.optimizer.step(grads, lr, grad_norm)
        self.reducer.gather_parameters()
        self.step += 1
        return {'loss': loss, 'grad_norm': grad_norm, 'lr': lr, 'muon_lr': lr / P.lr * P.muon_lr,
                'tokens': self.step * TOKENS, 'cursor': self.step * 2 * P.microbatch * P.accum}

    @torch.no_grad()
    def validate(self):
        slots = self.valid.offsets[self.rank::2]
        nll = torch.zeros((), dtype=torch.float64, device=self.device)
        count = torch.zeros((), dtype=torch.int64, device=self.device)
        error = None
        try:
            for i in range(0, len(slots), P.microbatch):
                batch = host_batch(self.valid, slots[i:i + P.microbatch])
                main = self.model.loss(*device_batch(batch, self.device))
                nll.add_(main.sum(dtype=torch.float64))
                count.add_(main.numel())
        except (OSError, RuntimeError, ValueError) as exc:
            error = f'{type(exc).__name__}: {exc}'
        share_error(error)
        dist.all_reduce(nll)
        dist.all_reduce(count)
        value, total = nll.item(), count.item()
        if total != VALID_NUM * SEQ or not math.isfinite(value):
            raise ValueError(f'Invalid validation NLL/count: {value}/{total}')
        return {'shape': [VALID_NUM, SEQ], 'rank_shapes': [[VALID_NUM // 2, SEQ]] * 2,
                'loss': value / total, 'nll_sum': value, 'count': total, 'weight_source': 'raw'}

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.reducer.close()


def save(run, trainer, run_id, code, elapsed, budget):
    rank, step = trainer.rank, trainer.step
    generation, error = None, None
    if rank == 0:
        generation = f'{step:012d}-{time.time_ns()}'
        try:
            (run / 'checkpoints' / generation).mkdir(parents=True)
        except OSError as exc:
            error = str(exc)
    generation, error = choose((generation, error))
    if error:
        raise OSError(error)
    root = run / 'checkpoints' / generation
    path = root / f'rank-{rank}.pt'
    part = path.with_suffix('.pt.part')
    try:
        state = {'raw': {name: rec.tensor.detach() for name, rec in trainer.model.params.items()},
                 'optimizer': trainer.optimizer.state_dict(), 'step': step, 'tokens': step * TOKENS,
                 'cursor': step * 2 * P.microbatch * P.accum, 'seed': SEED, 'run_id': run_id,
                 'code_sha256': code, 'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()}
        with part.open('xb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
        shard = {'file': path.name, 'bytes': path.stat().st_size, 'sha256': sha256(path)}
    except Exception as exc:
        shard = {'error': f'{type(exc).__name__}: {exc}'}
    shards = [None, None]
    dist.all_gather_object(shards, shard)
    if any('error' in item for item in shards):
        raise RuntimeError(f'Checkpoint shard write failed: {shards}')
    if rank != 0:
        return choose(None)
    try:
        if elapsed() >= budget:
            raise TimeoutError('Checkpoint shards finished after cutoff')
        atomic_json(root / 'manifest.json', {'generation': generation, 'step': step, 'shards': shards,
                    'committed_utc': time.time(), 'code_sha256': code, 'run_id': run_id})
        atomic_json(run / 'checkpoints' / 'current.json', {'generation': generation})
        published = time.time()
        if elapsed() >= budget:
            raise TimeoutError('Checkpoint publication finished after cutoff')
    except Exception as exc:
        choose((None, f'{type(exc).__name__}: {exc}'))
        raise
    return choose((published, None))


class Log:
    def __init__(self, run, run_id, project, config):
        self.path, self.run_id, self.event, self.remote = run / 'metrics.jsonl', run_id, 0, None
        if project is not None:
            import swanlab
            from dotenv import dotenv_values

            key = os.getenv('SWANLAB_API_KEY') or os.getenv('SWANDB_KEY')
            if not key:
                values = dotenv_values(Path.home() / '.env', interpolate=False, encoding='utf-8-sig')
                key = values.get('SWANLAB_API_KEY') or values.get('SWANDB_KEY')
            if not key or not swanlab.login(api_key=key, save=False):
                raise RuntimeError('SwanLab credentials unavailable')
            self.remote = swanlab.init(id=run_id, resume='allow', project=project, public=True,
                                       name=run.name, config=config, mode='online', on_online_error='raise',
                                       log_dir=str(run / 'swanlog'))
            if self.remote.mode != 'online' or not self.remote.url.startswith('https://'):
                raise RuntimeError('SwanLab did not expose an online run URL')

    def record(self, phase, step, elapsed, **fields):
        row = {'phase': phase, 'step': step, 'elapsed': elapsed, 'event_id': self.event,
               'run_id': self.run_id, 'utc': datetime.now(timezone.utc).isoformat(), **fields}
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        if self.remote is not None:
            try:
                self.remote.log({f'{phase}/{k}': v for k, v in row.items() if type(v) in (int, float)}, step=self.event)
            except Exception as exc:
                print(f'SwanLab event {self.event} pending: {type(exc).__name__}', flush=True)
        self.event += 1


def check_devices():
    if os.getenv('CUDA_VISIBLE_DEVICES') != '2,3' or os.getenv('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
        raise ValueError('Requires physical GPU 2,3 with CUDA_DEVICE_ORDER=PCI_BUS_ID')
    rows = subprocess.check_output(['nvidia-smi', '-i', '2,3', '--query-gpu=uuid,pci.bus_id',
                                    '--format=csv,noheader'], text=True).splitlines()
    reported = [tuple(value.strip() for value in row.split(',')) for row in rows]
    if tuple(uid for uid, _ in reported) != DEVICES or torch.cuda.device_count() != 2:
        raise RuntimeError('GPU UUID or CUDA device count mismatch')
    for i, (uid, _) in enumerate(reported):
        props = torch.cuda.get_device_properties(i)
        if ('A100-SXM4-80GB' not in props.name or (props.major, props.minor) != (8, 0)
                or str(props.uuid).removeprefix('GPU-') != uid.removeprefix('GPU-')):
            raise RuntimeError(f'Unexpected CUDA device at logical rank {i}')
    return [{'uuid': uid, 'pci_bus_id': pci} for uid, pci in reported]


def run_training(args, config):
    rank = int(os.environ['RANK'])
    if int(os.environ['WORLD_SIZE']) != 2 or int(os.environ['LOCAL_RANK']) != rank:
        raise ValueError('Requires two local torchrun ranks')
    devices = check_devices()
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group('nccl')
    trainer, log = None, None
    try:
        mode, run = args.mode, args.run.resolve()
        formal = mode == 'formal'
        entry = (float(os.environ['DDP_START_UTC']), float(os.environ['DDP_START_MONO'])) if formal else (time.time(), time.monotonic())
        start_utc, start_mono = entry
        elapsed = lambda: max(time.time() - start_utc, time.monotonic() - start_mono)
        if formal and (elapsed() >= BUDGET or start_utc > args.start_by or start_utc + BUDGET > args.deadline - 900):
            raise TimeoutError('Launcher left insufficient time for formal training and acceptance')
        code = code_hashes()
        if formal and json.loads(args.freeze.read_text(encoding='utf-8')) != code:
            raise ValueError('Frozen source hashes disagree')
        manifest = verify_manifest(args.data)
        corpus, valid = (Corpus(args.data, split, manifest) for split in ('train', 'valid'))
        if len(corpus.ids) != 2_727_120_452:
            raise ValueError('Unexpected OWT train size')
        torch.cuda.reset_peak_memory_stats(device)
        trainer = Trainer(corpus, valid, rank, device)
        admission = None
        if rank == 0:
            try:
                if formal and shutil.disk_usage(run.parent).free < args.free_bytes:
                    raise OSError('Insufficient measured checkpoint reserve')
                run.mkdir(parents=False, exist_ok=False)
                run_id = secrets.token_hex(8)
                log = Log(run, run_id, args.project if mode != 'probe' else None, config | {'code_sha256': code})
                url = log.remote.url if log.remote is not None else None
                atomic_json(run / 'run.json', config | {'start_utc': start_utc, 'code_sha256': code,
                            'devices': devices, 'run_id': run_id, 'swanlab_url': url})
                admission = (run_id, url, None)
            except Exception as exc:
                admission = (None, None, f'{type(exc).__name__}: startup failed')
        run_id, url, error = choose(admission)
        if error:
            raise RuntimeError(error)
        rows, times, validations = [], [], []
        slot, last_step = 1, 0
        step_s, valid_s, save_s = args.step_reserve, args.validation_reserve, args.save_reserve
        published = None
        while True:
            choice = None
            if rank == 0:
                try:
                    if formal:
                        t = elapsed()
                        action = plan_action(t, slot, trainer.step > last_step, step_s, valid_s, save_s)
                        choice = (action, P.lr * rate_ratio(t / BUDGET), t, None)
                    else:
                        steps = 10 if mode == 'probe' else 2
                        action = 'train' if trainer.step < steps else 'valid' if mode == 'smoke' else 'stop'
                        choice = (action, P.lr * rate_ratio((trainer.step + 1) / 100), elapsed(), None)
                except TimeoutError as exc:
                    choice = (None, None, None, str(exc))
            action, lr, start, error = choose(choice)
            if error:
                raise TimeoutError(error)
            if action == 'stop':
                break
            began = time.monotonic()
            if action == 'train':
                event = trainer.update(lr)
                torch.cuda.synchronize(device)
                seconds = max_seconds(time.monotonic() - began, device)
                step_s = max(step_s, seconds)
                if rank == 0:
                    log.record('train', trainer.step, elapsed(), **event, step_seconds=seconds)
                times.append(seconds)
                if not formal:
                    rows.append(event | {'step': trainer.step, 'step_seconds': seconds})
                continue
            event = trainer.validate()
            valid_s = max(valid_s, max_seconds(time.monotonic() - began, device))
            end = choose(elapsed() if rank == 0 else None)
            terminal = slot == 32 if formal else True
            if formal and (end >= min((slot + 1) * INTERVAL, BUDGET) or trainer.step <= last_step):
                raise TimeoutError(f'Validation {slot} did not finish in its window')
            validations.append(event['loss'])
            if rank == 0:
                log.record('valid', trainer.step, end, **event, slot=slot, start_elapsed=start, terminal=terminal,
                           tokens=trainer.step * TOKENS)
            last_step, slot = trainer.step, slot + 1
            if terminal:
                begin = time.monotonic()
                published, err = save(run, trainer, run_id, code, elapsed, BUDGET)
                if err:
                    raise OSError(err)
                save_s = max_seconds(time.monotonic() - begin, device)
                break
        memory = [None, None]
        dist.all_gather_object(memory, (torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)))
        if rank == 0:
            if formal and (len(validations) != 32 or published is None or elapsed() >= BUDGET):
                raise ValueError('Formal run did not commit all 32 points and a timely terminal checkpoint')
            result = {'status': 'complete', 'start_utc': start_utc, 'end_utc': time.time(), 'elapsed': elapsed(),
                      'step': trainer.step, 'tokens': trainer.step * TOKENS, 'validation_count': len(validations),
                      'terminal_checkpoint_step': trainer.step if published is not None else None,
                      'published_utc': published, 'last8_mean': math.fsum(validations[-8:]) / 8 if formal else None,
                      'code_sha256': code, 'run_id': run_id, 'swanlab_url': url,
                      'budget_seconds': BUDGET, 'valid_every_seconds': INTERVAL,
                      'peak_allocated': [a for a, _ in memory], 'peak_reserved': [r for _, r in memory],
                      'max_update_seconds': max(times), 'max_validation_seconds': valid_s,
                      'save_seconds': save_s, 'updates': rows,
                      'parameters': {name: list(rec.tensor.shape) for name, rec in trainer.model.params.items()}}
            atomic_json(run / 'result.json', result)
            print(json.dumps({'status': 'complete', 'run': str(run), 'url': url}), flush=True)
    finally:
        if trainer is not None:
            trainer.close()
        dist.destroy_process_group()
        if log is not None and log.remote is not None:
            log.remote.finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('formal', 'probe', 'smoke'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--project')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--start-by', type=float)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--step-reserve', type=float, default=0)
    parser.add_argument('--validation-reserve', type=float, default=0)
    parser.add_argument('--save-reserve', type=float, default=0)
    parser.add_argument('--free-bytes', type=int, default=20 << 30)
    args = parser.parse_args()
    config = {'preset': asdict(P), 'seed': SEED, 'mode': args.mode, 'budget_seconds': BUDGET,
              'valid_every_seconds': INTERVAL, 'validation_shape': [VALID_NUM, SEQ], 'world_size': 2,
              'tokens_per_step': TOKENS, 'resume': None, 'weight_source': 'raw', 'swanlab_mode': 'online',
              'swanlab_project': args.project, 'deadline': args.deadline}
    if args.preview:
        print(json.dumps(config | {'code_sha256': code_hashes()}, sort_keys=True))
        return
    if args.mode != 'probe' and not args.project:
        parser.error('SwanLab project is required')
    if args.mode == 'formal' and (not args.freeze or not all(
            x is not None and math.isfinite(x) and x > 0 for x in
            (args.start_by, args.deadline, args.step_reserve, args.validation_reserve, args.save_reserve))):
        parser.error('Formal requires frozen sources, absolute deadline, and measured reserves')
    if P.microbatch * P.accum * SEQ * 2 != TOKENS or args.run.exists():
        parser.error('Invalid update size or nonempty run path')
    run_training(args, config)


if __name__ == '__main__':
    main()
