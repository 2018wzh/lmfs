"""The fixed D329 recipe, with ordered FP32 master parameters."""

import math
from dataclasses import dataclass

import torch

import ops
from attn import attention, continuous_segments


@dataclass(frozen=True)
class Preset:
    name: str = 'd329'
    layers: int = 24
    width: int = 1024
    heads: int = 16
    ff: int = 2816
    vocab: int = 32000
    seq: int = 4096
    microbatch: int = 2
    accum: int = 4
    lr: float = 1e-3
    muon_lr: float = .01
    wsd_start: float = .675
    local: int = 1024
    v1: float = .5

    @property
    def n_kv(self):
        return self.heads

    @property
    def head_dim(self):
        return self.width // self.heads

    @property
    def tokens_per_update(self):
        return 2 * self.seq * self.microbatch * self.accum


P = Preset()


@dataclass
class ParameterRecord:
    name: str
    tensor: torch.Tensor
    role: str
    fan_in: int
    fan_out: int
    lr_scale: float = 1.
    eps_scale: float = 1.
    decay_scale: float = 1.
    init_std: float | None = None


class Model:
    def __init__(self, preset, device, *, seed=337):
        self.preset = p = preset
        self.device = torch.device(device)
        self.compute_dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        self.params: dict[str, ParameterRecord] = {}
        self._generator = torch.Generator(device=self.device).manual_seed(seed)
        d = p.width

        # Registration determines the reducer's order; matrix draws also determine
        # the seeded weights. Allocate O and down in place, before the FFN gate.
        self.embedding = self._matrix('embedding', d, p.vocab, role='embedding')
        self.blocks = []
        for i in range(p.layers):
            name = f'layers.{i}'
            self.blocks.append({
                'attn_norm': self._gain(f'{name}.attn_norm', d),
                'q': self._matrix(f'{name}.q', d, d),
                'k': self._matrix(f'{name}.k', d, d),
                'v': self._matrix(f'{name}.v', d, d),
                'o': self._matrix(f'{name}.o', d, d, residual=True),
                'ffn_norm': self._gain(f'{name}.ffn_norm', d),
                'up': self._matrix(f'{name}.ffn_up', d, p.ff),
                'down': self._matrix(f'{name}.ffn_down', p.ff, d, residual=True),
                'gate': self._matrix(f'{name}.ffn_gate', d, p.ff),
            })
        logit = math.log(p.v1 / (1 - p.v1))
        self.v1_gates = {
            i: self._parameter(f'layers.{i}.v1_logit', self._full((), logit), 'gate', 1, 1)
            for i in range(1, p.layers)
        }
        self.final_norm = self._gain('final_norm', d)
        self.readout = self._matrix('readout', d, p.vocab, role='readout')
        inv_freq = 10000. ** (-torch.arange(0, p.head_dim, 2, dtype=torch.float32, device=self.device) / p.head_dim)
        angles = torch.outer(torch.arange(p.seq, dtype=torch.float32, device=self.device), inv_freq)
        self.cos, self.sin = angles.cos(), angles.sin()

    def _parameter(self, name, tensor, role, fan_in, fan_out, *, init_std=None):
        tensor.requires_grad_()
        self.params[name] = ParameterRecord(name, tensor, role, fan_in, fan_out,
                                            decay_scale=0. if role in ('norm', 'gate') else 1.,
                                            init_std=init_std)
        return tensor

    def _matrix(self, name, fan_in, fan_out, *, role='hidden', residual=False):
        weight = torch.empty((fan_out, fan_in), dtype=torch.float32, device=self.device)
        std = 0. if residual else (1. if role == 'embedding' else math.sqrt(2 / (fan_in + fan_out)))
        limit = math.erf(3 / math.sqrt(2))
        # Zero-residual matrices still consume their full A3 RNG draws.
        weight.uniform_(-limit, limit, generator=self._generator)
        if std == 0.:
            weight.zero_()
        else:
            weight.erfinv_().mul_(std * math.sqrt(2)).clamp_(-3 * std, 3 * std)
        return self._parameter(name, weight, role, fan_in, fan_out, init_std=std)

    def _full(self, shape, value):
        return torch.full(shape, value, dtype=torch.float32, device=self.device)

    def _gain(self, name, d):
        gain = torch.ones((d,), dtype=torch.float32, device=self.device)
        return self._parameter(name, gain, 'norm', d, d)

    def _attention(self, i, h, docs, first_value):
        p, block = self.preset, self.blocks[i]
        b, t, d = h.shape
        x = ops.rms_norm(h, block['attn_norm']).to(self.compute_dtype)
        q = ops.linear(x, block['q']).view(b, t, p.heads, p.head_dim)
        k = ops.linear(x, block['k']).view(b, t, p.heads, p.head_dim)
        v_raw = ops.linear(x, block['v']).view(b, t, p.heads, p.head_dim)
        q = ops.rope(q, self.cos[:t], self.sin[:t]).transpose(1, 2)
        k = ops.rope(k, self.cos[:t], self.sin[:t]).transpose(1, 2)
        v = v_raw
        if first_value is not None:
            v = torch.lerp(v, first_value, self.v1_gates[i].sigmoid().to(v.dtype))
        window = p.local if i % 4 != 3 else 0
        attended = attention(q, k, v.transpose(1, 2), docs, window=window)
        return ops.linear(attended.transpose(1, 2).reshape(b, t, d), block['o']), v_raw

    def _ffn(self, i, h):
        block = self.blocks[i]
        x = ops.rms_norm(h, block['ffn_norm']).to(self.compute_dtype)
        up = ops.linear(x, block['up'])
        gate = ops.linear(x, block['gate'])
        return ops.linear(ops.swiglu(gate, up), block['down'])

    def _check_inputs(self, ids, docs, *, next_token=False):
        extra = int(next_token)
        if ids.ndim != 2 or ids.shape[0] == 0 or not 1 + extra <= ids.shape[1] <= self.preset.seq + extra:
            raise ValueError('token IDs must be [B,T] with nonempty batch and valid sequence length')
        if ids.device != self.embedding.device or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError('token IDs must be integers on the model device')
        if (docs is None or docs.shape != ids.shape or docs.device != ids.device
                or docs.dtype not in (torch.int32, torch.int64)):
            raise ValueError('document IDs must be an integer tensor matching token IDs')

    def _hidden(self, tokens, docs):
        docs = continuous_segments(docs)
        h = self.embedding[tokens]
        first_value = None
        for i in range(self.preset.layers):
            attended, v_raw = self._attention(i, h, docs, first_value)
            h = torch.add(h, attended, alpha=1.)
            h = torch.add(h, self._ffn(i, h), alpha=1.)
            if i == 0:
                first_value = v_raw
            del v_raw
        return ops.rms_norm(h, self.final_norm)

    def hidden(self, ids, docs):
        """Return final normalized [B,T,D] features for corpus-validated token IDs."""
        self._check_inputs(ids, docs)
        return self._hidden(ids, docs)

    def logits(self, hidden):
        return ops.linear(hidden, self.readout)

    def loss(self, ids, docs):
        """Return [B,T-1] next-token NLL, including targets across DOC boundaries."""
        self._check_inputs(ids, docs, next_token=True)
        h = self._hidden(ids[:, :-1], docs[:, :-1])
        return ops.linear_nll(h, self.readout, ids[:, 1:])
