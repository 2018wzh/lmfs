import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

TOKENIZER_SHA = '5fd37580e97f5d0a709ec6f8e250062f422dda57e32b7dd610176a41fc49fa69'
SOURCE_SHA = {
    'train': 'bbeb7f291a981ecfd5cf44b84d0f654b9e96c53dff99f2556b7d2cccaf8c1918',
    'valid': '2406f278e71829d273b315e9b403285baea7022b26a96d2728dd8b776ea40660',
}
VOCAB, EOS, SEQ, VALID_NUM, SEED = 32000, 256, 4096, 256, 336
FILES = ('tokenizer.json', 'train.npy', 'train_eos.npy', 'valid.npy', 'valid_eos.npy', 'valid_offsets.npy')
SCHEMA = 1
TRAIN_COUNT = 2_727_120_452


def sha256(path):
    digest = hashlib.sha256()
    buffer = memoryview(bytearray(1 << 20))
    with open(path, 'rb') as f:
        while count := f.readinto(buffer):
            digest.update(buffer[:count])
    return digest.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.part')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def num_windows(count, seq):
    if seq <= 0 or count <= seq:
        raise ValueError('Need at least one complete next-token window')
    return (count - 1) // seq


def validation_offsets(count, seq=SEQ, samples=VALID_NUM, seed=SEED):
    n = num_windows(count, seq)
    if not 0 < samples <= n:
        raise ValueError(f'Validation needs {samples} complete windows, available {n}')
    rng = np.random.Generator(np.random.PCG64(seed))
    return (np.sort(rng.choice(n, samples, replace=False)) * seq).astype('<i8', copy=False)


def verify_manifest(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest['schema'] != SCHEMA or set(manifest['files']) != set(FILES)
            or manifest['seed'] != SEED or manifest['sequence'] != SEQ or manifest['samples'] != VALID_NUM
            or manifest['vocab'] != VOCAB or manifest['eos'] != EOS or manifest['count']['train'] != TRAIN_COUNT
            or manifest['tokenizer_source']['sha256'] != TOKENIZER_SHA
            or manifest['files']['tokenizer.json']['sha256'] != TOKENIZER_SHA
            or {k: v['sha256'] for k, v in manifest['sources'].items()} != SOURCE_SHA):
        raise ValueError(f'{root}: OWT manifest contract mismatch')
    for name, record in manifest['files'].items():
        path = root / name
        if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
            raise ValueError(f'{path}: cached size or SHA-256 mismatch')
    return manifest


class Corpus:
    def __init__(self, root, split, manifest):
        root = Path(root)
        self.ids = np.load(root / f'{split}.npy', mmap_mode='r', allow_pickle=False)
        self.eos = np.load(root / f'{split}_eos.npy', mmap_mode='r', allow_pickle=False)
        self.offsets = np.load(root / 'valid_offsets.npy', allow_pickle=False) if split == 'valid' else None
        if (self.ids.dtype.str != '<u2' or self.ids.shape != (manifest['count'][split],)
                or self.eos.dtype.str != '<i8' or self.eos.ndim != 1):
            raise ValueError(f'{split}: invalid corpus headers')
        if split == 'valid' and (self.offsets.dtype.str != '<i8'
                                 or not np.array_equal(self.offsets, validation_offsets(len(self.ids)))):
            raise ValueError('Invalid validation offsets')

    def batch(self, offsets, seq, *, docs=False):
        ids = np.empty((len(offsets), seq + 1), dtype=np.int64)
        document = np.empty_like(ids) if docs else None
        for i, start in enumerate(offsets):
            end = start + seq + 1
            if start < 0 or end > len(self.ids):
                raise ValueError(f'Incomplete window starting at {start}')
            ids[i] = self.ids[start:end]
            if docs:
                document[i] = document_ids(self.eos, start, end)
        return ids, document


def document_ids(eos_positions, start, end):
    return np.searchsorted(eos_positions, np.arange(start, end, dtype=np.int64), side='left')


class SlotSampler:
    def __init__(self, count, seq, *, seed=SEED, cursor=0):
        self.n, self.seq, self.seed = num_windows(count, seq), seq, seed
        self.cursor, self._cached_epoch, self._order = cursor, -1, None
        if cursor < 0:
            raise ValueError('Negative sample cursor')

    @property
    def epoch(self):
        return self.cursor // self.n

    def take(self, rank, world_size, microbatch):
        if not 0 <= rank < world_size or microbatch <= 0:
            raise ValueError('Invalid rank or microbatch')
        start = self.cursor + rank * microbatch
        self.cursor += world_size * microbatch
        result = np.empty(microbatch, dtype=np.int64)
        for i in range(microbatch):
            epoch, slot = divmod(start + i, self.n)
            if epoch != self._cached_epoch:
                self._order = np.random.Generator(np.random.PCG64(self.seed + epoch)).permutation(self.n)
                self._cached_epoch = epoch
            result[i] = self._order[slot] * self.seq
        return result
