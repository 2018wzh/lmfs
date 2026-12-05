import hashlib
import json
import os
import re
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
    for suffix in ('*.py', '*.sh'):
        files.extend((root / 'scripts').glob(suffix))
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


def _error(exc):
    return f'{type(exc).__name__}: {exc}'


def _valid_generation(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9]{12,}-[0-9]+', value) is not None


def _positive_int(value):
    return type(value) is int and value > 0


class Checkpoints:
    def __init__(self, run, identity):
        self.root = Path(run) / 'checkpoints'
        self.identity = identity
        self.rank, self.size = _world()

    def save(self, step, state):
        created = None
        if self.rank == 0 and _positive_int(step):
            try:
                generation = f'{step:012d}-{time.time_ns()}'
                (self.root / generation).mkdir(parents=True, mode=0o700)
                created = (generation, step)
            except (OSError, ValueError) as exc:
                created = _error(exc)
        created = _broadcast(created)
        if created is None:
            raise ValueError('Checkpoint must follow a completed update')
        if isinstance(created, str):
            raise RuntimeError(f'Checkpoint generation creation failed: {created}')
        generation, expected_step = created
        root = self.root / generation
        target = root / f'rank-{self.rank}.pt'
        part = root / f'rank-{self.rank}.pt.part'
        try:
            if not _positive_int(step) or step != expected_step:
                raise ValueError(f'Rank {self.rank} checkpoint step does not match rank 0')
            with part.open('xb') as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(part, target)
            result = {'file': target.name, **fingerprint(target)}
        except Exception as exc:
            # Even a serializer exception must reach the same collective as successful writes.
            result = {'error': _error(exc)}
        records = _all_status(result, self.size)
        error = None
        if self.rank == 0:
            if any('error' in record for record in records):
                error = f'Checkpoint shard write failed: {records}'
            else:
                try:
                    prior = self._pointer(required=False)
                    previous = prior['generation'] if prior else None
                    atomic_json(root / 'manifest.json', {'generation': generation, 'step': step,
                                'identity': self.identity, 'shards': records, 'committed_utc': time.time()})
                    # Stage in the new generation. Only the final replace publishes it.
                    staged = root / 'current.json'
                    atomic_json(staged, {'generation': generation, 'previous': previous})
                    os.replace(staged, self.root / 'current.json')
                except (OSError, TypeError, ValueError) as exc:
                    error = f'Checkpoint manifest publication failed: {_error(exc)}'
                else:
                    if prior and prior['previous'] is not None:
                        # Retiring an older generation cannot undo a published pointer.
                        shutil.rmtree(self.root / prior['previous'], ignore_errors=True)
            if error is not None:
                try:
                    shutil.rmtree(root)
                except OSError as exc:
                    error += f'; unpublished generation cleanup failed: {_error(exc)}'
        error = _broadcast(error)
        if error is not None:
            raise RuntimeError(error)
        return root / 'manifest.json'

    def _pointer(self, *, required):
        try:
            pointer = json.loads((self.root / 'current.json').read_text(encoding='utf-8'))
        except FileNotFoundError:
            if required:
                raise ValueError('No published checkpoint generation')
            return None
        if (not isinstance(pointer, dict) or not _valid_generation(pointer.get('generation'))
                or 'previous' not in pointer
                or (pointer['previous'] is not None and not _valid_generation(pointer['previous']))
                or pointer['generation'] == pointer['previous']):
            raise ValueError('Invalid checkpoint pointer')
        return pointer

    def load(self, manifest_path=None):
        state = None
        try:
            pointer = self._pointer(required=True)
            root = self.root.resolve()
            candidate = (root / pointer['generation'] / 'manifest.json' if manifest_path is None
                         else Path(manifest_path).absolute())
            generation = candidate.parent.name
            if candidate.name != 'manifest.json' or candidate.parent.parent.resolve() != root:
                raise ValueError('Checkpoint must be a manifest in this run')
            if generation not in (pointer['generation'], pointer['previous']):
                raise ValueError('Checkpoint generation was not published')
            manifest_path = root / generation / 'manifest.json'
            if candidate.resolve() != manifest_path:
                raise ValueError('Checkpoint manifest must belong to the published generation')

            m = json.loads(manifest_path.read_text(encoding='utf-8'))
            if not isinstance(m, dict) or m.get('generation') != generation:
                raise ValueError('Invalid checkpoint manifest generation')
            if 'identity' not in m or m['identity'] != self.identity:
                raise ValueError('Checkpoint identity mismatch (code, assets, model, world or run)')
            step, committed = m.get('step'), m.get('committed_utc')
            if not _positive_int(step) or type(committed) not in (int, float) or not 0 < committed < float('inf'):
                raise ValueError('Invalid checkpoint manifest step or commit time')
            shards = m.get('shards')
            if not isinstance(shards, list) or len(shards) != self.size:
                raise ValueError('Invalid checkpoint shard table for this world size')
            for rank, record in enumerate(shards):
                if (not isinstance(record, dict) or record.get('file') != f'rank-{rank}.pt'
                        or not _positive_int(record.get('bytes'))
                        or not isinstance(record.get('sha256'), str)
                        or re.fullmatch(r'[0-9a-f]{64}', record['sha256']) is None):
                    raise ValueError(f'Invalid checkpoint shard record for rank {rank}')
            record = shards[self.rank]
            path = manifest_path.parent / record['file']
            if path.is_symlink() or fingerprint(path) != {k: record[k] for k in ('bytes', 'sha256')}:
                raise ValueError(f'Invalid checkpoint shard {path}')
            state = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
            if not isinstance(state, dict) or not _positive_int(state.get('step')) or state['step'] != step:
                raise ValueError('Checkpoint step mismatch')
            status = (generation, step, None)
        except Exception as exc:
            # File selection, schema, and deserialization share one rank-local failure phase.
            status = (None, None, _error(exc))
        statuses = _all_status(status, self.size)
        errors = [error for _, _, error in statuses]
        if any(errors):
            raise ValueError(f'Checkpoint rejected: {errors}')
        if any(item[:2] != status[:2] for item in statuses):
            raise ValueError('Checkpoint rejected: ranks selected different generations or steps')
        return state
