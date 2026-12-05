from pathlib import Path

import numpy as np


VOCAB = 32000
EOS = 256
SEQ = 4096
VALID_NUM = 256


class Corpus:
    def __init__(self, root, split):
        root = Path(root)
        self.ids = np.load(root / f'{split}.npy', mmap_mode='r')
        self.eos = np.load(root / f'{split}_eos.npy', mmap_mode='r')
        self.offsets = np.load(root / 'valid_offsets.npy') if split == 'valid' else None

    def batch(self, offsets, seq=SEQ):
        ids = np.empty((len(offsets), seq + 1), dtype=np.int64)
        docs = np.empty_like(ids)
        for i, start in enumerate(offsets):
            end = start + seq + 1
            ids[i] = self.ids[start:end]
            docs[i] = np.searchsorted(self.eos, np.arange(start, end, dtype=np.int64), side='left')
        return ids, docs


class SlotSampler:
    def __init__(self, count, seq=SEQ, seed=337):
        self.windows = (count - 1) // seq
        self.seq = seq
        self.seed = seed
        self.cursor = 0
        self._epoch = -1
        self._order = None

    def take(self, rank, world_size, microbatch):
        start = self.cursor + rank * microbatch
        self.cursor += world_size * microbatch
        offsets = np.empty(microbatch, dtype=np.int64)
        for i in range(microbatch):
            epoch, slot = divmod(start + i, self.windows)
            if epoch != self._epoch:
                self._order = np.random.Generator(np.random.PCG64(self.seed + epoch)).permutation(self.windows)
                self._epoch = epoch
            offsets[i] = self._order[slot] * self.seq
        return offsets
