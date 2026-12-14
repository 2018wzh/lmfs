import math
from dataclasses import dataclass

import torch

import ops
from attention import attention, continuous_segments


@dataclass(frozen=True)
class Config:
    name: str = 'd329'
    layers: int = 24
    width: int = 1024
    heads: int = 16
    ff: int = 2816
    vocab: int = 32000
    seq: int = 4096
    local_window: int = 1024
    microbatch: int = 2
    accum: int = 4
    lr: float = 6e-4
    muon_lr: float = 0.002
    wsd_start: float = 0.65
    seed: int = 337
    budget_seconds: int = 28_800
    valid_every_seconds: int = 900

    @property
    def head_dim(self):
        return self.width // self.heads

    @property
    def tokens_per_step(self):
        return 2 * self.seq * self.microbatch * self.accum


CONFIG = Config()


class Model:
    def __init__(self, device, config=CONFIG):
        self.config = config
        self.device = torch.device(device)
        self.params: dict[str, torch.Tensor] = {}
        self.hidden_names: set[str] = set()
        self._rng = torch.Generator(device=self.device).manual_seed(config.seed)
        d = config.width

        # Registration order fixes DDP bucket layout and RNG draw order (ffn_down before ffn_gate).
        self.embedding = self._matrix('embedding', d, config.vocab, hidden=False, std=1.0)
        self.blocks = []
        for i in range(config.layers):
            prefix = f'layers.{i}'
            self.blocks.append({
                'attn_norm': self._gain(f'{prefix}.attn_norm', d),
                'q': self._matrix(f'{prefix}.q', d, d),
                'k': self._matrix(f'{prefix}.k', d, d),
                'v': self._matrix(f'{prefix}.v', d, d),
                'o': self._matrix(f'{prefix}.o', d, d),
                'q_norm': self._gain(f'{prefix}.q_norm', config.head_dim),
                'k_norm': self._gain(f'{prefix}.k_norm', config.head_dim),
                'ffn_norm': self._gain(f'{prefix}.ffn_norm', d),
                'up': self._matrix(f'{prefix}.ffn_up', d, config.ff),
                'down': self._matrix(f'{prefix}.ffn_down', config.ff, d),
                'gate': self._matrix(f'{prefix}.ffn_gate', d, config.ff),
            })
        self.final_norm = self._gain('final_norm', d)
        self.readout = self._matrix('readout', d, config.vocab, hidden=False)

        inv_freq = 10000.0 ** (-torch.arange(0, config.head_dim, 2, dtype=torch.float32, device=self.device) / config.head_dim)
        angles = torch.outer(torch.arange(config.seq, dtype=torch.float32, device=self.device), inv_freq)
        self.cos, self.sin = angles.cos(), angles.sin()

    def _matrix(self, name, fan_in, fan_out, *, hidden=True, std=None):
        weight = torch.empty((fan_out, fan_in), dtype=torch.float32, device=self.device)
        std = math.sqrt(2.0 / (fan_in + fan_out)) if std is None else std
        limit = math.erf(3.0 / math.sqrt(2.0))
        weight.uniform_(-limit, limit, generator=self._rng)
        weight.erfinv_().mul_(std * math.sqrt(2.0)).clamp_(-3.0 * std, 3.0 * std)
        weight.requires_grad_()
        self.params[name] = weight
        if hidden:
            self.hidden_names.add(name)
        return weight

    def _gain(self, name, d):
        gain = torch.ones((d,), dtype=torch.float32, device=self.device, requires_grad=True)
        self.params[name] = gain
        return gain

    def _attention(self, i, h, docs):
        config, block = self.config, self.blocks[i]
        b, t, d = h.shape
        x = ops.rms_norm(h, block['attn_norm']).to(torch.bfloat16)
        q = ops.linear(x, block['q']).view(b, t, config.heads, config.head_dim)
        k = ops.linear(x, block['k']).view(b, t, config.heads, config.head_dim)
        v = ops.linear(x, block['v']).view(b, t, config.heads, config.head_dim)
        q = ops.rms_norm(q, block['q_norm'])
        k = ops.rms_norm(k, block['k_norm'])
        q = ops.rope(q, self.cos[:t], self.sin[:t]).transpose(1, 2)
        k = ops.rope(k, self.cos[:t], self.sin[:t]).transpose(1, 2)
        window = config.local_window if i % 4 != 3 else 0
        out = attention(q, k, v.transpose(1, 2), docs, window=window)
        return ops.linear(out.transpose(1, 2).reshape(b, t, d), block['o'])

    def _ffn(self, i, h):
        block = self.blocks[i]
        x = ops.rms_norm(h, block['ffn_norm']).to(torch.bfloat16)
        return ops.linear(ops.swiglu(ops.linear(x, block['gate']), ops.linear(x, block['up'])), block['down'])

    def loss(self, ids, docs):
        docs = continuous_segments(docs[:, :-1])
        h = self.embedding[ids[:, :-1]]
        for i in range(self.config.layers):
            h = torch.add(h, self._attention(i, h, docs), alpha=1.0)
            h = torch.add(h, self._ffn(i, h), alpha=1.0)
        return ops.linear_nll(ops.rms_norm(h, self.final_norm), self.readout, ids[:, 1:])
