"""Causal n-gram lookup and context-gated Engram readout."""

import math

import torch

from ..segments import continuous_segments
from ..train.ops import _work_dtype, causal_conv, linear, rms_norm


_ROWS = 4093
_TABLE_WIDTH = 32
_BASES = (257, 263)


def _previous(tokens, lag, sentinel, visible):
    previous = torch.empty_like(tokens)
    previous[..., :lag].fill_(sentinel)
    past = tokens[..., :-lag]
    if visible is not None:
        past = past.masked_fill(~visible, sentinel)
    previous[..., lag:].copy_(past)
    return previous


class Engram:
    """Read four sparse memory rows per token and return the additive branch."""

    def __init__(self, m, prefix):
        self.vocab = m.preset.vocab
        width = m.preset.width
        self.tables = tuple(
            m._matrix(f'{prefix}.table.{n}.{base}', _TABLE_WIDTH, _ROWS, role='embedding', std=1.)
            for n in (2, 3) for base in _BASES
        )
        memory_width = len(self.tables) * _TABLE_WIDTH
        self.key = m._matrix(f'{prefix}.key', memory_width, width)
        self.value = m._matrix(f'{prefix}.value', memory_width, width)
        self.conv = m._matrix(f'{prefix}.conv', width, 4, std=0.02)

    def hash_addresses(self, tokens, docs=None):
        """Return bigram then trigram addresses, in base 257, 263 order within each pair."""
        tokens = tokens.to(torch.long)
        same = None if docs is None else docs[..., 1:] == docs[..., :-1]
        older_same = None if same is None else same[..., 1:] & same[..., :-1]
        prev = _previous(tokens, 1, self.vocab, same)
        older = _previous(tokens, 2, self.vocab, older_same)
        bigrams = tuple((prev * base + tokens).remainder(_ROWS) for base in _BASES)
        trigrams = tuple(
            (older * (base * base % _ROWS) + address).remainder(_ROWS)
            for base, address in zip(_BASES, bigrams)
        )
        return (*bigrams, *trigrams)

    def __call__(self, hidden, tokens, docs=None, *, presegmented=False):
        docs = docs if presegmented else continuous_segments(docs)
        addresses = self.hash_addresses(tokens, docs)
        retrieved = torch.cat([table[address] for table, address in zip(self.tables, addresses)], dim=-1)
        dtype = _work_dtype(hidden)
        query = rms_norm(hidden.to(dtype))
        key = rms_norm(linear(retrieved, self.key).to(dtype))
        gate = ((query * key).sum(dim=-1, keepdim=True) / math.sqrt(hidden.shape[-1])).sigmoid()
        gated = gate * linear(retrieved, self.value).to(dtype)
        filtered = causal_conv(rms_norm(gated), self.conv, docs, dilation=3, presegmented=True)
        return torch.addcmul(gated, filtered, filtered.sigmoid()).to(hidden.dtype)
