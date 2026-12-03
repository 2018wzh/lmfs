import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist

from ..assets import atomic_json, fingerprint


def code_identity():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    files = list(root.glob('*.py'))
    for directory in ('train', 'research', 'parallel'):
        files.extend(p for p in (root / directory).rglob('*') if p.suffix in ('.py', '.cu'))
    files.extend(p for p in (root / 'scripts').glob('*.sh'))
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b'\0')
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def _broadcast(value):
    if dist.is_initialized():
        objects = [value]
        dist.broadcast_object_list(objects, src=0)
        return objects[0]
    return value


def _all_status(value, size):
    if size == 1:
        return [value]
    objects = [None] * size
    dist.all_gather_object(objects, value)
    return objects


class Checkpoints:
    def __init__(self, run, identity):
        self.root = Path(run) / 'checkpoints'
        self.identity = identity
        self.rank, self.size = _world()

    def save(self, step, state):
        if step < 1:
            raise ValueError('Checkpoint must follow a completed update')
        generation = _broadcast(f'{step:012d}-{time.time_ns()}' if self.rank == 0 else None)
        root = self.root / generation
        target = root / f'rank-{self.rank}.pt'
        part = root / f'rank-{self.rank}.pt.part'
        try:
            root.mkdir(parents=True, mode=0o700, exist_ok=True)
            with part.open('xb') as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(part, target)
            result = {'file': target.name, **fingerprint(target)}
        except (OSError, RuntimeError, ValueError) as exc:
            result = {'error': f'{type(exc).__name__}: {exc}'}
        records = _all_status(result, self.size)
        if any('error' in record for record in records):
            raise RuntimeError(f'Checkpoint shard write failed: {records}')
        error = None
        if self.rank == 0:
            try:
                atomic_json(root / 'manifest.json', {'generation': generation, 'step': step,
                            'identity': self.identity, 'shards': records, 'committed_utc': time.time()})
                prior = self._pointer(required=False)
                previous = prior['generation'] if prior else None
                atomic_json(self.root / 'current.json', {'generation': generation, 'previous': previous})
                for sub in self.root.iterdir():
                    if (sub.name not in (generation, previous) and sub.is_dir() and not sub.is_symlink()
                            and (sub / 'manifest.json').is_file()):
                        shutil.rmtree(sub)
            except (OSError, ValueError) as exc:
                error = str(exc)
        error = _broadcast(error)
        if error:
            raise RuntimeError(f'Checkpoint manifest publication failed: {error}')
        return root / 'manifest.json'

    def _pointer(self, *, required):
        try:
            return json.loads((self.root / 'current.json').read_text(encoding='utf-8'))
        except FileNotFoundError:
            if required:
                raise ValueError('No published checkpoint generation')
            return None

    def load(self, manifest_path=None):
        if manifest_path is None:
            generation = self._pointer(required=True)['generation']
            manifest_path = self.root / generation / 'manifest.json'
        else:
            manifest_path = Path(manifest_path).resolve()
            if manifest_path.name != 'manifest.json' or manifest_path.parent.parent != self.root.resolve():
                raise ValueError('Checkpoint must be a manifest in this run')
            pointer = self._pointer(required=True)
            if manifest_path.parent.name not in (pointer['generation'], pointer['previous']):
                raise ValueError('Checkpoint generation was not published')
        all_errors = None
        state = None
        try:
            m = json.loads(manifest_path.read_text(encoding='utf-8'))
            if m['generation'] != manifest_path.parent.name or m['identity'] != self.identity or len(m['shards']) != self.size:
                raise ValueError('Checkpoint identity mismatch (code, assets, model, world or run)')
            record = m['shards'][self.rank]
            path = manifest_path.parent / f'rank-{self.rank}.pt'
            if record['file'] != path.name or fingerprint(path) != {k: record[k] for k in ('bytes', 'sha256')}:
                raise ValueError(f'Invalid checkpoint shard {path}')
            state = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
            if state['step'] != m['step']:
                raise ValueError('Checkpoint step mismatch')
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            all_errors = f'{type(exc).__name__}: {exc}'
        errors = _all_status(all_errors, self.size)
        if any(errors):
            raise ValueError(f'Checkpoint rejected: {errors}')
        return state
