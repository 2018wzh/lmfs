import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist

from data import Corpus, SEQ, SlotSampler, VALID_NUM
from model import CONFIG, Model
from optimizer import GradientReducer, Optimizer


DEFAULT_DATA = Path('/mnt/mnt/zjdx/data/wzhgjz/owt')
BUDGET = CONFIG.budget_seconds
INTERVAL = CONFIG.valid_every_seconds
TOKENS = CONFIG.tokens_per_step
END_MARGIN = 40.0


def broadcast_object(value):
    box = [value]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def lr_scale(progress):
    progress = min(max(progress, 0.0), 1.0)
    if progress < 0.02:
        return progress / 0.02
    decay = min(1.0, max(0.0, (progress - CONFIG.wsd_start) / (1.0 - CONFIG.wsd_start)))
    return 1.0 - 0.9 * decay


def load_swanlab_key(env_file=None):
    for name in ('SWANLAB_API_KEY', 'SWANDB_KEY'):
        if value := os.getenv(name):
            return value
    paths = [env_file] if env_file is not None else [Path.home() / '.env', Path.cwd() / '.env']
    for path in paths:
        if not path.is_file():
            continue
        for raw in path.read_text(encoding='utf-8-sig').splitlines():
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('export '):
                line = line[7:].strip()
            key, sep, value = line.partition('=')
            if sep and key.strip() in ('SWANLAB_API_KEY', 'SWANDB_KEY'):
                value = value.strip().strip('"\'')
                if value:
                    return value
    return None


def pin_batch(corpus, offsets):
    ids, docs = corpus.batch(offsets, SEQ)
    return torch.from_numpy(ids).pin_memory(), torch.from_numpy(docs).pin_memory()


@torch.no_grad()
def validate(model, valid_data, rank, device):
    slots = valid_data.offsets[rank::2]
    nll = torch.zeros((), dtype=torch.float64, device=device)
    count = torch.zeros((), dtype=torch.int64, device=device)
    for i in range(0, len(slots), CONFIG.microbatch):
        ids, docs = pin_batch(valid_data, slots[i:i + CONFIG.microbatch])
        loss = model.loss(ids.to(device, non_blocking=True), docs.to(device, non_blocking=True))
        nll.add_(loss.sum(dtype=torch.float64))
        count.add_(loss.numel())
    dist.all_reduce(nll)
    dist.all_reduce(count)
    return nll.item() / count.item()


def save_checkpoint(run_dir, model, optimizer, rank, step):
    torch.save({
        'model': {name: param.detach() for name, param in model.params.items()},
        'optimizer': optimizer.state_dict(),
        'step': step,
        'tokens': step * TOKENS,
    }, run_dir / f'checkpoint_rank{rank}.pt')


def open_swanlab(run_dir, project, env_file, config):
    import swanlab

    key = load_swanlab_key(env_file)
    swanlab.login(api_key=key, save=False)
    return swanlab.init(
        project=project,
        experiment_name=run_dir.name,
        config=config,
        mode='online',
        public=True,
        logdir=str(run_dir / 'swanlog'),
    )


def train(args):
    rank = int(os.environ['RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dist.init_process_group('nccl')

    run_dir = args.run.resolve()
    train_data = Corpus(args.data, 'train')
    valid_data = Corpus(args.data, 'valid')
    model = Model(device, CONFIG)
    reducer = GradientReducer(model.params)
    optimizer = Optimizer(model.params, model.hidden_names, CONFIG.muon_lr / CONFIG.lr)
    sampler = SlotSampler(len(train_data.ids), SEQ, seed=CONFIG.seed)
    pool = ThreadPoolExecutor(max_workers=1)

    remote = None
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        if not args.local:
            remote = open_swanlab(run_dir, args.project, args.env_file, asdict(CONFIG))
    dist.barrier()

    metrics_path = run_dir / 'metrics.jsonl'
    log_step = 0

    def log_event(phase, step, elapsed, **fields):
        nonlocal log_step
        row = {'phase': phase, 'step': step, 'elapsed': round(elapsed, 3), **fields}
        with metrics_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        if remote is not None:
            remote.log({f'{phase}/{k}': v for k, v in fields.items() if type(v) in (int, float)}
                       | {f'{phase}/elapsed': elapsed}, step=log_step)
        log_step += 1

    def prefetch():
        return [pool.submit(pin_batch, train_data, sampler.take(rank, 2, CONFIG.microbatch)) for _ in range(CONFIG.accum)]

    start_time = time.monotonic()
    next_valid = float(INTERVAL)
    step = 0
    valid_losses = []
    pending = prefetch()

    try:
        while True:
            decision = None
            if rank == 0:
                elapsed = time.monotonic() - start_time
                if args.steps is not None:
                    action = 'train' if step < args.steps else 'final'
                    lr = CONFIG.lr * lr_scale((step + 1) / max(args.steps, 100))
                elif elapsed >= BUDGET - END_MARGIN:
                    action = 'final'
                    lr = CONFIG.lr * lr_scale(1.0)
                elif step > 0 and elapsed >= next_valid:
                    action = 'valid'
                    lr = CONFIG.lr * lr_scale(elapsed / BUDGET)
                else:
                    action = 'train'
                    lr = CONFIG.lr * lr_scale(elapsed / BUDGET)
                decision = (action, lr)
            action, lr = broadcast_object(decision)

            if action == 'train':
                t0 = time.monotonic()
                batches = [future.result() for future in pending]
                pending = prefetch()
                reducer.begin()
                nll = torch.zeros((), dtype=torch.float64, device=device)
                for i, (ids, docs) in enumerate(batches, 1):
                    if i == CONFIG.accum:
                        reducer.final_microbatch()
                    loss = model.loss(ids.to(device, non_blocking=True), docs.to(device, non_blocking=True))
                    loss.sum().backward()
                    nll.add_(loss.detach().sum(dtype=torch.float64))
                grads, norm = reducer.finish(TOKENS)
                dist.all_reduce(nll)
                train_loss, grad_norm = nll.item() / TOKENS, norm.item()
                optimizer.step(grads, lr, grad_norm)
                step += 1
                torch.cuda.synchronize(device)
                if rank == 0:
                    log_event(
                        'train', step, time.monotonic() - start_time,
                        loss=train_loss, grad_norm=grad_norm, lr=lr,
                        muon_lr=lr / CONFIG.lr * CONFIG.muon_lr,
                        tokens=step * TOKENS, step_seconds=round(time.monotonic() - t0, 4),
                    )
                continue

            val_loss = validate(model, valid_data, rank, device)
            valid_losses.append(val_loss)
            if rank == 0:
                elapsed = time.monotonic() - start_time
                log_event('valid', step, elapsed, loss=val_loss, shape=[VALID_NUM, SEQ], tokens=step * TOKENS)
                next_valid += INTERVAL
                print(f'[step {step} | {elapsed:.0f}s] valid loss = {val_loss:.6f}', flush=True)

            if action == 'final':
                save_checkpoint(run_dir, model, optimizer, rank, step)
                dist.barrier()
                break

        if rank == 0:
            last8 = math.fsum(valid_losses[-8:]) / min(len(valid_losses), 8)
            summary = {
                'step': step,
                'tokens': step * TOKENS,
                'elapsed': round(time.monotonic() - start_time, 2),
                'valid_count': len(valid_losses),
                'last8_mean': last8,
                'swanlab_url': remote.url if remote is not None else None,
            }
            (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
            print(json.dumps(summary, indent=2), flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        reducer.close()
        dist.destroy_process_group()
        if remote is not None:
            remote.finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--project', default='lmfs-assignment3')
    parser.add_argument('--env-file', type=Path, default=None)
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--local', action='store_true')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
