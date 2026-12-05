import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from ..presets import layer_sites
from ..research.depth import AttentionResiduals, CoLA, ngpt_project_axis, ngpt_residual, unit_norm
from ..research.experts import PEER, SparseExperts, router_auxiliary
from ..research.memory import Engram
from ..research.recurrent import RecurrentBlock
from ..segments import continuous_segments
from . import ops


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
    project_axis: int | None = None
    init_std: float | None = None


def _zero_connected(h):
    return h[0, 0, 0].float() * 0.


class Model:
    """Decoder-only language model with stable FP32 leaves and logical [out,in] matrices."""

    def __init__(self, preset, device, *, seed=336):
        self.preset = preset
        self.device = torch.device(device)
        self.compute_dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        self.params: dict[str, ParameterRecord] = {}
        self._parameter_ids = set()
        self._generator = None if self.device.type == 'meta' else torch.Generator(device=self.device).manual_seed(seed)
        self.width_scale = preset.width / 512 if preset.mup or preset.completep else 1.
        self.residual_scale = 24 / preset.layers if preset.completep else 1.
        self.readout_scale = 1 / self.width_scale
        self.diagnostics = None   # Assign a dict outside graph capture to collect detached samples.
        p = preset
        d, kv = p.width, p.n_kv * p.head_dim
        self.ngpt = p.variant == 'ngpt'
        self.moe = p.variant in ('moe', 'looped_moe')
        self.embedding = self._matrix('embedding', d, p.vocab, role='embedding', project_axis=self._axis('embedding'))
        self.blocks = []
        canon_bypass = []
        self.sites = tuple(layer_sites(p))
        physical = p.layers // 2 if p.variant == 'looped_moe' else p.layers
        for i, (_, window) in enumerate(self.sites[:physical]):
            name = f'layers.{i}'
            block = {}
            if not self.ngpt:
                block['attn_norm'] = self._gain(f'{name}.attn_norm', d)
            if window is None:
                block['recurrent'] = RecurrentBlock(self, f'{name}.{p.variant}', p.variant)
            else:
                for short, out_dim in (('q', d), ('k', kv), ('v', kv), ('o', d)):
                    block[short] = self._projection(f'{name}.{short}', d, out_dim, short, residual=short == 'o')
                if p.qk or self.ngpt:
                    block['q_norm'] = self._gain(f'{name}.q_norm', (p.heads, p.head_dim))
                    block['k_norm'] = self._gain(f'{name}.k_norm', (p.n_kv, p.head_dim))
            if not self.ngpt:
                block['ffn_norm'] = self._gain(f'{name}.ffn_norm', d)
            else:
                block['attn_alpha'] = self._channel_gate(f'{name}.attn_alpha', d, .05)
                block['ffn_alpha'] = self._channel_gate(f'{name}.ffn_alpha', d, .05)
            if self.moe:
                block['experts'] = SparseExperts(self, f'{name}.moe')
            elif p.variant == 'peer' and i == p.layers // 2:
                block['peer'] = PEER(self, f'{name}.peer')
            else:
                block['up'] = self._projection(f'{name}.ffn_up', d, p.ff, 'up')
                block['down'] = self._projection(f'{name}.ffn_down', p.ff, d, 'down', residual=True)
                if p.ffn == 'swiglu':
                    block['gate'] = self._projection(f'{name}.ffn_gate', d, p.ff, 'gate')
            if p.canon and window is not None:
                kernel = torch.empty((p.canon, d), dtype=torch.float32, device=self.device)
                if p.canon_bypass:
                    canon_bypass.append(kernel)
                else:
                    kernel.zero_()
                    kernel[0].fill_(1)
                block['canon'] = self._parameter(f'{name}.canon', kernel, 'convolution', p.canon, p.canon)
            if p.x0:
                block['x0_a'] = self._gate(f'{name}.x0_a', 1.)
                block['x0_b'] = self._gate(f'{name}.x0_b', 0.)
            self.blocks.append(block)
        attention_sites = [i for i, (_, window) in enumerate(self.sites) if window is not None]
        self.first_value_site = attention_sites[0] if p.v1 else None
        self.v1_gates = {
            i: self._gate(f'layers.{i}.v1_logit', math.log(p.v1 / (1 - p.v1)))
            for i in attention_sites[1:]
        } if p.v1 else {}
        self.unet_gates = {
            i: self._gate(f'layers.{i}.unet_alpha', 0.)
            for i in range((p.layers + 1) // 2, p.layers)
        } if p.unet else {}
        self.final_norm = None if self.ngpt else self._gain('final_norm', d, residual=False)
        self.readout = self._matrix('readout', d, p.vocab, role='readout', project_axis=self._axis('readout'))
        self.readout_gain = self._channel_gate('readout_gain', p.vocab, d**-.5) if self.ngpt else None
        self.value_embedding = self._matrix('value_embedding', kv, p.vocab, role='embedding') if p.value_embedding else None
        self.mtp_readout = self._matrix('mtp_readout', d, p.vocab, role='readout') if p.has_aux else None
        self.engram = Engram(self, f'layers.{min(2, p.layers - 1)}.engram') if p.variant == 'engram' else None
        self.attnres = (AttentionResiduals(self, block_size=None if p.variant == 'attnres_full' else p.attnres_block)
                        if p.variant in ('attnres_full', 'attnres_block') else None)
        with torch.no_grad():
            for kernel in canon_bypass:
                self._init_normal(kernel, p.canon ** -0.5)
        inv_freq = 10000. ** (-torch.arange(0, p.head_dim, 2, dtype=torch.float32, device=self.device) / p.head_dim)
        angles = torch.outer(torch.arange(p.seq, dtype=torch.float32, device=self.device), inv_freq)
        self.cos, self.sin = angles.cos(), angles.sin()

    def _init_normal(self, tensor, std):
        if tensor.is_meta:
            return
        limit = math.erf(3 / math.sqrt(2))
        tensor.uniform_(-limit, limit, generator=self._generator)
        if std == 0:
            tensor.zero_()
        else:
            tensor.erfinv_().mul_(std * math.sqrt(2)).clamp_(-3 * std, 3 * std)

    def _parameter(self, name, tensor, role, fan_in, fan_out, *, residual=True, project_axis=None):
        """Register one master tensor; shared users retain the same tensor object."""
        if name in self.params or id(tensor) in self._parameter_ids:
            raise ValueError(f'duplicate parameter {name!r}')
        if tensor.dtype != torch.float32 or not tensor.is_leaf or not tensor.is_contiguous():
            raise ValueError(f'parameter {name!r} must be a contiguous FP32 leaf')
        tensor = tensor.requires_grad_()
        self._parameter_ids.add(id(tensor))
        width = self.width_scale
        lr = 1 / width if role == 'hidden' else 1.
        eps = (self.residual_scale if residual else 1.) / width
        decay = width if role == 'hidden' else (0. if role in ('norm', 'gate') else 1.)
        self.params[name] = ParameterRecord(name, tensor, role, fan_in, fan_out, lr, eps, decay, project_axis)
        return tensor

    def _matrix(self, name, fan_in, fan_out, *, role='hidden', residual=False, std=None, project_axis=None):
        weight = torch.empty((fan_out, fan_in), dtype=torch.float32, device=self.device)
        if std is None:
            if role == 'embedding':
                std = 1.
            elif role == 'readout':
                std = math.sqrt(2 / (fan_in / self.width_scale + fan_out))
            else:
                # A1's fan scaling already implements variance proportional to 1/width
                # for hidden matrices whose two dimensions scale with model width.
                std = math.sqrt(2 / (fan_in + fan_out))
        if residual:
            if self.preset.init == 'zero_residual':
                std = 0.
            elif self.preset.init == 'small_residual':
                std *= 0.01
        if name == 'readout' and self.preset.init == 'zero_head':
            std = 0.
        self._init_normal(weight, std)
        if project_axis is not None and not weight.is_meta:
            weight.copy_(unit_norm(weight, dim=project_axis))
        tensor = self._parameter(name, weight, role, fan_in, fan_out,
                                 residual=role not in ('embedding', 'readout'), project_axis=project_axis)
        self.params[name].init_std = std
        return tensor

    def _gain(self, name, shape, *, residual=True):
        if isinstance(shape, int):
            shape = (shape,)
        gain = torch.ones(shape, dtype=torch.float32, device=self.device)
        return self._parameter(name, gain, 'norm', shape[-1], shape[-1], residual=residual)

    def _gate(self, name, start):
        gate = torch.full((), start, dtype=torch.float32, device=self.device)
        return self._parameter(name, gate, 'gate', 1, 1)

    def _channel_gate(self, name, width, start):
        v = torch.full((width,), start, dtype=torch.float32, device=self.device)
        return self._parameter(name, v, 'gate', width, width)

    def _axis(self, projection):
        return ngpt_project_axis(projection) if self.ngpt else None

    def _projection(self, name, fan_in, fan_out, projection, *, residual=False):
        if self.preset.variant == 'cola':
            return CoLA(self, name, fan_in, fan_out, residual=residual)
        return self._matrix(name, fan_in, fan_out, residual=residual, project_axis=self._axis(projection))

    def _project(self, x, weight):
        if self.preset.projection_precision != 'baseline':
            return ops.int8_linear(x, weight, int8_dw=self.preset.projection_precision == 'int8_dw')
        return weight(x) if isinstance(weight, CoLA) else ops.linear(x, weight)

    def _attention(self, index, x, docs, first_value, value_embedding):
        physical, window = self.sites[index]
        block, p = self.blocks[physical], self.preset
        batch, tokens, width = x.shape
        if not self.ngpt:
            x = ops.rms_norm(x, block['attn_norm'])
        if window is None:
            return block['recurrent'](x.to(self.compute_dtype), docs, presegmented=True), None
        if p.canon:
            filtered = ops.causal_conv(x, block['canon'], docs, presegmented=True)
            x = torch.add(x, filtered, alpha=p.canon_bypass) if p.canon_bypass else filtered
        x = x.to(self.compute_dtype)
        q = self._project(x, block['q']).view(batch, tokens, p.heads, p.head_dim)
        k = self._project(x, block['k']).view(batch, tokens, p.n_kv, p.head_dim)
        v_raw = self._project(x, block['v']).view(batch, tokens, p.n_kv, p.head_dim)
        if p.qk and not self.ngpt:
            q = ops.rms_norm(q, block['q_norm'])
            k = ops.rms_norm(k, block['k_norm'])
        q = ops.rope(q, self.cos[:tokens], self.sin[:tokens])
        k = ops.rope(k, self.cos[:tokens], self.sin[:tokens])
        if self.ngpt:
            q = (unit_norm(q.float()) * block['q_norm']).to(q.dtype)
            k = (unit_norm(k.float()) * block['k_norm']).to(k.dtype)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        v = v_raw
        if first_value is not None:
            v = torch.lerp(v, first_value, self.v1_gates[index].sigmoid().to(v.dtype))
        if value_embedding is not None:
            v = v + value_embedding
        if self.diagnostics is not None:
            self._record_qk(index, q, k, docs, window)
        attended = ops.attention(q, k, v.transpose(1, 2), window=window, docs=docs,
                                 scale=math.sqrt(p.head_dim) if self.ngpt else None, presegmented=True)
        return self._project(attended.transpose(1, 2).reshape(batch, tokens, width), block['o']), v_raw

    def _ffn(self, index, x, training, route_stats=None):
        block = self.blocks[self.sites[index][0]]
        x = (x if self.ngpt else ops.rms_norm(x, block['ffn_norm'])).to(self.compute_dtype)
        if 'experts' in block:
            return block['experts'](x, training=training, route_stats=route_stats)
        if 'peer' in block:
            return block['peer'](x), None
        up = self._project(x, block['up'])
        if self.preset.ffn == 'swiglu':
            gate = self._project(x, block['gate'])
            if self.preset.variant == 'cola':
                act = gate * up
            else:
                if self.ngpt:
                    gate = gate * math.sqrt(self.preset.width)
                act = ops.swiglu(gate, up)
        elif self.preset.ffn == 'relu2':
            act = ops.relu2(up)
        else:
            act = ops.gelu(up)
        return self._project(act, block['down']), None

    def _block(self, index, x, docs, first_value, value_embedding, training, route_stats=None):
        attended, v_raw = self._attention(index, x, docs, first_value, value_embedding)
        block = self.blocks[self.sites[index][0]]
        if self.ngpt:
            h = ngpt_residual(x, attended, block['attn_alpha'])
            ffn, auxiliary = self._ffn(index, h, training)
            h = ngpt_residual(h, ffn, block['ffn_alpha'])
        else:
            h = torch.add(x, attended, alpha=self.residual_scale)
            ffn, auxiliary = self._ffn(index, h, training, route_stats)
            h = torch.add(h, ffn, alpha=self.residual_scale)
        return h, v_raw if index == self.first_value_site else None, auxiliary

    @contextmanager
    def _skip_recompute_diagnostics(self):
        saved, self.diagnostics = self.diagnostics, None
        try:
            yield
        finally:
            self.diagnostics = saved

    @torch.no_grad()
    def _record_qk(self, index, q, k, docs, window):
        # Same causal/window/document constraints as attention, on one small sample.
        name = f'layers.{index}'
        step = max(1, (q.shape[-2] + 31) // 32)
        q, k = q[0, 0, ::step].float(), k[0, 0, ::step].float()
        self.diagnostics[f'{name}.q_rms'] = q.square().mean().sqrt()
        self.diagnostics[f'{name}.k_rms'] = k.square().mean().sqrt()
        pos = torch.arange(q.shape[0], device=q.device) * step
        lag = pos[:, None] - pos[None, :]
        keep = lag >= 0
        if window:
            keep &= lag < window
        if docs is not None:
            sample = docs[0, ::step]
            keep &= sample[:, None] == sample[None, :]
        score = (q @ k.T * q.shape[-1] ** -0.5).masked_fill(~keep, torch.inf).flatten().sort().values
        last = keep.sum() - 1
        self.diagnostics[f'{name}.sample_score_quantiles'] = score[
            torch.stack((last // 20, last // 2, last * 19 // 20))]

    def _check_ids(self, ids, docs, *, targets):
        lower, upper = (2, self.preset.seq + 1) if targets else (1, self.preset.seq)
        if ids.ndim != 2 or ids.shape[0] == 0 or not lower <= ids.shape[1] <= upper:
            raise ValueError(f'expected token IDs [B,T] with nonempty batch and {lower} <= T <= {upper}')
        if ids.device != self.embedding.device or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError('token IDs must be integers on the model device')
        if docs is not None and (docs.shape != ids.shape or docs.device != ids.device
                                 or docs.dtype not in (torch.int32, torch.int64)):
            raise ValueError('document IDs must be an integer tensor matching token IDs')
        if self.preset.doc and docs is None:
            raise ValueError('document isolation requires document IDs')

    def hidden(self, tokens, docs=None, *, training=False):
        """Return final normalized [B,T,D] features and the router auxiliary scalar."""
        self._check_ids(tokens, docs, targets=False)
        ops._check_targets(tokens, self.preset.vocab)
        return self._hidden(tokens, docs, training=training)

    def _hidden(self, tokens, docs, *, training):
        p = self.preset
        docs = continuous_segments(docs) if p.doc else None
        h = self.embedding[tokens]
        if self.ngpt:
            h = unit_norm(h)
        if self.attnres is not None:
            depth = self.attnres.start(h)
            for i in range(p.layers):
                attended, _ = self._attention(i, depth.mix(), docs, None, None)
                depth.append(attended.float())
                ffn, _ = self._ffn(i, depth.mix(), training)
                depth.append(ffn.float())
            h = ops.rms_norm(depth.mix(), self.final_norm)
            return h, _zero_connected(h)
        x0 = h if p.x0 else None
        first_value = None
        values = (self.value_embedding[tokens].to(self.compute_dtype).unflatten(-1, (p.n_kv, p.head_dim))
                  if self.value_embedding is not None else None)
        shallow = []
        router_stats = [] if training and self.moe else None
        checkpoint_options = {}
        if self.diagnostics is not None:
            checkpoint_options['context_fn'] = lambda: (nullcontext(), self._skip_recompute_diagnostics())
        for i, (physical, _) in enumerate(self.sites):
            block = self.blocks[physical]
            if self.engram is not None and i == min(2, p.layers - 1):
                h = h + self.engram(h.to(self.compute_dtype), tokens, docs, presegmented=True)
            if p.x0:
                h = torch.addcmul(block['x0_a'] * h, block['x0_b'], x0)
            if i in self.unet_gates:
                h = torch.addcmul(h, self.unet_gates[i], shallow.pop())
            if p.recompute and not self.moe and i % p.recompute_every == 0 and torch.is_grad_enabled():
                h, new_value, _ = checkpoint(self._block, i, h, docs, first_value, values, training,
                                             use_reentrant=False, preserve_rng_state=False, **checkpoint_options)
            else:
                h, new_value, _ = self._block(i, h, docs, first_value, values, training, router_stats)
            if new_value is not None:
                first_value = new_value
                if self.diagnostics is not None and first_value.requires_grad:
                    def record_first_value(grad):
                        self.diagnostics['v1_grad_rms'] = grad.detach().float().square().mean().sqrt()
                    first_value.register_hook(record_first_value)
            if p.unet and i < p.layers // 2:
                shallow.append(h)
            if self.diagnostics is not None:
                self.diagnostics[f'layers.{i}.activation_rms'] = h.detach().float().square().mean().sqrt()
        if self.diagnostics is not None:
            self.diagnostics['retained_skip_elements'] = (int(p.x0) + (p.layers // 2 if p.unet else 0)) * h.numel()
            self.diagnostics['retained_value_elements'] = sum(v.numel() for v in (first_value, values) if v is not None)
        if not self.ngpt:
            h = ops.rms_norm(h, self.final_norm)
        router = router_auxiliary(router_stats) if router_stats else None
        return h, _zero_connected(h) if router is None else router

    def logits(self, hidden):
        """Uncapped logits, including the parameterization's readout multiplier."""
        raw = ops.linear(hidden, self.readout)
        if self.readout_gain is not None:
            return raw.float() * (self.readout_gain * math.sqrt(self.preset.width)) * self.readout_scale
        return raw if self.readout_scale == 1 else raw.float() * self.readout_scale

    def losses(self, ids, docs=None, *, training, aux_count=None, _validated_ids=False):
        """Return main per-token NLL, unweighted t+2 NLL sum/count, and router loss."""
        self._check_ids(ids, docs, targets=True)
        p = self.preset
        if not _validated_ids:
            ops._check_targets(ids, p.vocab)
        h, router = self._hidden(ids[:, :-1], docs[:, :-1] if docs is not None else None, training=training)
        target = ids[:, 1:]
        if self.ngpt:
            main = ops.nll_from_logits(self.logits(h), target, cap=p.cap, _validated_targets=True)
        else:
            main = ops.linear_nll(h, self.readout, target, cap=p.cap, scale=self.readout_scale, cce=p.cce,
                                  _validated_targets=True)
        if not training or self.mtp_readout is None:
            return main, h.new_zeros((), dtype=torch.float32), 0, router
        h_aux, target = h[:, :-1], ids[:, 2:]
        if target.numel() == 0 or aux_count == 0:
            return main, _zero_connected(h), 0, router
        if docs is None:
            count = target.numel()
        else:
            left = docs[:, :-2] == docs[:, 1:-1]
            valid = left & (docs[:, 1:-1] == docs[:, 2:])
            count = aux_count if aux_count is not None else int(valid.sum().item())
            if not count:
                return main, _zero_connected(h), 0, router
            target = target.masked_fill(~valid, -1)
        aux = ops.linear_nll(h_aux, self.mtp_readout, target, scale=self.readout_scale, cce=p.cce,
                             _validated_targets=True)
        return main, aux.sum(), count, router
