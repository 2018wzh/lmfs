import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .assets import atomic_json, fingerprint, sha256

TOKENIZER = Path('outputs/a4206cc4bdcf/tokenizer.json')
TOKENIZER_SHA = '5fd37580e97f5d0a709ec6f8e250062f422dda57e32b7dd610176a41fc49fa69'
SOURCE_SHA = {
    'train': 'bbeb7f291a981ecfd5cf44b84d0f654b9e96c53dff99f2556b7d2cccaf8c1918',
    'valid': '2406f278e71829d273b315e9b403285baea7022b26a96d2728dd8b776ea40660',
}
VOCAB, EOS, SEQ, VALID_NUM, SEED = 32000, 256, 4096, 256, 336
FILES = ('tokenizer.json', 'train.npy', 'train_eos.npy', 'valid.npy', 'valid_eos.npy', 'valid_offsets.npy')
SCHEMA = 1


def load_tokenizer(a1, path):
    spec = importlib.util.spec_from_file_location('_a3_a1_bpe', Path(a1) / 'bpe.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bpe = module.BPE()
    bpe.load(Path(path).with_suffix(''))
    if len(bpe.vocab) != VOCAB or bpe.encode('<|endoftext|>') != [EOS]:
        raise ValueError('Unexpected OWT vocabulary/EOS')
    return bpe


def encode_file(bpe, source, output, eos_output, *, block_bytes=8 << 20):
    count = bpe.encode_to_file(source, output, block_bytes=block_bytes)
    tokens = np.load(output, mmap_mode='r', allow_pickle=False)
    try:
        if tokens.dtype.str != '<u2' or tokens.shape != (count,) or not count:
            raise ValueError(f'{output}: unexpected token array')
        matches = []
        for start in range(0, count, 1 << 22):
            block = tokens[start:start + (1 << 22)]
            if block.max() >= VOCAB:
                raise ValueError(f'{output}: token out of vocabulary')
            matches.append(np.flatnonzero(block == EOS) + start)
            del block
        np.save(eos_output, np.concatenate(matches).astype('<i8', copy=False), allow_pickle=False)
    finally:
        tokens._mmap.close()
    return count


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
            or manifest['vocab'] != VOCAB or manifest['eos'] != EOS
            or manifest['tokenizer_source']['sha256'] != TOKENIZER_SHA
            or manifest['files']['tokenizer.json']['sha256'] != TOKENIZER_SHA
            or {k: v['sha256'] for k, v in manifest['sources'].items()} != SOURCE_SHA):
        raise ValueError(f'{root}: OWT manifest contract mismatch')
    for name, record in manifest['files'].items():
        path = root / name
        if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
            raise ValueError(f'{path}: cached size or SHA-256 mismatch')
    return manifest


def prepare_owt(a1, data):
    a1 = Path(a1).resolve()
    root = Path(data) / 'owt'
    tokenizer = a1 / TOKENIZER
    sources = {name: a1 / 'data' / f'owt_{name}.txt' for name in SOURCE_SHA}
    records = {name: {'source': str(path), **fingerprint(path)} for name, path in sources.items()}
    tok_record = {'source': str(tokenizer), **fingerprint(tokenizer)}
    if {k: v['sha256'] for k, v in records.items()} != SOURCE_SHA or tok_record['sha256'] != TOKENIZER_SHA:
        raise ValueError('Local A1 OWT/tokenizer hashes differ from the official sources')
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        verify_manifest(root)
        return manifest_path
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.encode-', dir=root) as tmp:
        tmp = Path(tmp)
        bpe = load_tokenizer(a1, tokenizer)
        shutil.copyfile(tokenizer, tmp / 'tokenizer.json')
        counts = {}
        for name, path in sources.items():
            print(f'Encoding {name} from {path}', flush=True)
            counts[name] = encode_file(bpe, path, tmp / f'{name}.npy', tmp / f'{name}_eos.npy')
            print(f'Encoded {name}: {counts[name]:,} tokens', flush=True)
        np.save(tmp / 'valid_offsets.npy', validation_offsets(counts['valid']), allow_pickle=False)
        manifest = {
            'schema': SCHEMA, 'sources': records, 'tokenizer_source': tok_record, 'count': counts,
            'eos': EOS, 'vocab': VOCAB, 'sequence': SEQ, 'samples': VALID_NUM, 'seed': SEED,
            'files': {name: fingerprint(tmp / name) for name in FILES},
        }
        for name in FILES:
            os.replace(tmp / name, root / name)
        atomic_json(manifest_path, manifest)
    return manifest_path


class Corpus:
    def __init__(self, root, split, manifest):
        root = Path(root)
        self.ids = np.load(root / f'{split}.npy', mmap_mode='r', allow_pickle=False)
        self.eos = np.load(root / f'{split}_eos.npy', mmap_mode='r', allow_pickle=False)
        self.offsets = np.load(root / 'valid_offsets.npy', allow_pickle=False) if split == 'valid' else None
        if (self.ids.dtype.str != '<u2' or self.ids.shape != (manifest['count'][split],)
                or self.eos.dtype.str != '<i8' or self.eos.ndim != 1):
            raise ValueError(f'{split}: invalid corpus headers')
        if split == 'valid' and not np.array_equal(self.offsets, validation_offsets(len(self.ids))):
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
    """Each rank advances the same cursor but reads only its own microbatch slots."""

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
