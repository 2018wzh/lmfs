"""Overlapped gradient all-reduce and Muon with auxiliary cautious AdamW."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache, partial
from math import isfinite, log, sqrt
from numbers import Real

import torch
import torch.distributed as dist


_NORM_BLOCK = 1024
_NORM_CHUNK = 65536
_ADAM_BLOCK = 512
_BETA1, _BETA2 = 0.9, 0.95
_EPS, _DECAY = 1e-8, 0.1
_NS = ((3.4445, -4.7750, 2.0315),) * 5


def _unique(params):
    unique, seen = {}, set()
    for name, record in params.items():
        if id(record.tensor) not in seen:
            unique[name] = record
            seen.add(id(record.tensor))
    return unique


@dataclass(frozen=True)
class _Bucket:
    slots: tuple
    width: int


def _make_buckets(params, limit):
    """Group whole tensors in reverse registration order, without padding."""
    slots, width = [], 0
    for name, record in reversed(params.items()):
        numel = record.tensor.numel()
        if slots and width + numel > limit:
            yield _Bucket(tuple(slots), width)
            slots, width = [], 0
        slots.append((name, width, numel))
        width += numel
    if slots:
        yield _Bucket(tuple(slots), width)


@lru_cache(maxsize=1)
def _load_norm():
    global _norm_tl
    import triton
    import triton.language as _norm_tl

    @triton.jit(do_not_specialize=['INV', 'N', 'OFFSET'])
    def _normalize_norm(G, PARTS, INV, N, OFFSET, BLOCK: _norm_tl.constexpr):
        block = _norm_tl.program_id(0)
        i = block.to(_norm_tl.int64) * BLOCK + _norm_tl.arange(0, BLOCK)
        ok = i < N
        g = _norm_tl.load(G + i, ok, other=0) * INV
        _norm_tl.store(G + i, g, ok)
        wide = g.to(_norm_tl.float64)
        _norm_tl.store(PARTS + OFFSET + block, _norm_tl.sum(wide * wide, 0))

    return _normalize_norm


def _chunks(x):
    """Bound FP64 conversion even when the logical gradient is strided."""
    n = x.numel()
    if x.is_contiguous():
        flat = x.view(-1)
        for i in range(0, n, _NORM_CHUNK):
            yield flat.narrow(0, i, min(_NORM_CHUNK, n - i))
    elif n <= _NORM_CHUNK:
        yield x
    else:
        axis = max(range(x.ndim), key=x.size)
        width = max(1, _NORM_CHUNK // (n // x.size(axis)))
        for i in range(0, x.size(axis), width):
            yield from _chunks(x.narrow(axis, i, min(width, x.size(axis) - i)))


def _normalize_square_sum(grad, inv, wide_denominator):
    # An extreme divisor can need FP64 scaling even when the quotient fits FP32.
    if wide_denominator is None:
        grad.mul_(inv)
    accum = torch.zeros((), dtype=torch.float64, device=grad.device)
    for part in _chunks(grad):
        wide = part.to(torch.float64, memory_format=torch.contiguous_format)
        if wide_denominator is not None:
            wide.div_(wide_denominator)
            if wide is not part:
                part.copy_(wide)
                if part.dtype != torch.float64:
                    wide.copy_(part)  # Measure the rounded gradient delivered to the optimizer.
        flat = wide.reshape(-1)
        accum.add_(torch.dot(flat, flat))
    return accum


def _positive_denominator(value):
    if isinstance(value, torch.Tensor):
        if (value.ndim != 0 or value.layout != torch.strided or value.device.type not in ('cpu', 'cuda')
                or value.is_complex() or value.is_quantized):
            raise ValueError('Gradient denominator must be a finite positive scalar')
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError('Gradient denominator must be a finite positive scalar')
    try:
        value = float(value)
    except OverflowError:
        raise ValueError('Gradient denominator must be a finite positive scalar') from None
    if not isfinite(value) or value <= 0:
        raise ValueError('Gradient denominator must be a finite positive scalar')
    return value


class GradientReducer:
    """Reduce accumulated gradients once per update and divide by a global count.

    ``finish`` returns the gradients and their unclipped FP32 device norm. Leaf
    gradients retain their storage; packed collectives use a bounded staging ring.
    """

    def __init__(self, params, *, sharded=False, overlap=True, bucket_bytes=25 << 20):
        if sharded:
            raise ValueError('This reducer requires replicated parameters')
        if bucket_bytes <= 0:
            raise ValueError('bucket_bytes must be positive')
        self.params = _unique(params)
        self.owned = self.params.copy()
        self.tensors = {name: record.tensor for name, record in self.params.items()}
        first = next(iter(self.tensors.values()), None)
        self.device = first.device if first is not None else torch.device('cpu')
        initialized = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if initialized else 0
        self.world_size = dist.get_world_size() if initialized else 1
        self.backend = f'{dist.get_backend()}_all_reduce' if self.world_size > 1 else 'none'
        self._norm_tiles = sum((p.numel() + _NORM_BLOCK - 1) // _NORM_BLOCK
                               for p in self.tensors.values()) if self.device.type == 'cuda' else 0
        self._buckets = tuple(_make_buckets(self.params, max(1, bucket_bytes // 4)))
        self._depth = 2 if overlap else 1
        self._buffers = [None] * self._depth
        self._pending = deque()
        self._synthetic = {}
        self._next = 0
        self._armed = False
        self._ready = [0] * len(self._buckets)
        self._hooks = []
        if overlap and self.world_size > 1:
            for i, bucket in enumerate(self._buckets):
                for name, _, _ in bucket.slots:
                    self._hooks.append(self.tensors[name].register_post_accumulate_grad_hook(partial(self._arrived, i)))

    def begin(self):
        if self._pending:
            raise RuntimeError('Complete the previous gradient reduction before begin()')
        self._armed = False
        self._next = 0
        for i in range(len(self._ready)):
            self._ready[i] = 0
        for p in self.tensors.values():
            p.grad = None

    def final_microbatch(self):
        self._armed = bool(self._hooks)

    def _arrived(self, bucket_id, _):
        if not self._armed:
            return
        self._ready[bucket_id] += 1
        # The collective sequence must not depend on local gradient readiness.
        while self._next < len(self._buckets) and self._ready[self._next] == len(self._buckets[self._next].slots):
            self._launch()

    def _buffer(self, slot, size):
        buf = self._buffers[slot]
        if buf is None or buf.numel() < size:
            buf = self._buffers[slot] = torch.empty(size, dtype=torch.float32, device=self.device)
        return buf[:size]

    def _gradient(self, name):
        p = self.tensors[name]
        if p.grad is not None:
            return p.grad
        grad = self._synthetic.get(name)
        if grad is None:
            grad = self._synthetic[name] = torch.zeros_like(p, memory_format=torch.contiguous_format)
        return grad

    @torch.no_grad()
    def _launch(self):
        if len(self._pending) == self._depth:
            self._retire()
        i = self._next
        self._next += 1
        bucket = self._buckets[i]
        grad = self.tensors[bucket.slots[0][0]].grad
        if len(bucket.slots) == 1 and grad is not None and grad.is_contiguous():
            work = dist.all_reduce(grad.view(-1), op=dist.ReduceOp.SUM, async_op=True)
            self._pending.append((work, None, ()))
        else:
            flat = self._buffer(i % self._depth, bucket.width)
            for name, offset, size in bucket.slots:
                p = self.tensors[name]
                view = flat.narrow(0, offset, size).view(p.shape)
                if p.grad is None:
                    view.zero_()
                else:
                    view.copy_(p.grad)
            work = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True)
            self._pending.append((work, flat, bucket.slots))

    def _retire(self):
        work, flat, slots = self._pending.popleft()
        work.wait()
        for name, offset, size in slots:
            p = self.tensors[name]
            view = flat.narrow(0, offset, size).view(p.shape)
            if p.grad is None:
                self._synthetic[name] = view.clone()
            else:
                p.grad.copy_(view)

    @torch.no_grad()
    def finish(self, denominator):
        denominator = _positive_denominator(denominator)
        inv = 1.0 / denominator
        fp32 = torch.finfo(torch.float32)
        wide_denominator = (None if fp32.tiny <= inv <= fp32.max else
                            torch.full((), denominator, dtype=torch.float64, device=self.device))
        self._armed = False
        if self.world_size > 1:
            while self._next < len(self._buckets):
                self._launch()
            while self._pending:
                self._retire()
        cuda = self.device.type == 'cuda'
        if cuda:
            parts = torch.empty(self._norm_tiles, dtype=torch.float64, device=self.device)
            offset = 0
        else:
            square = torch.zeros((), dtype=torch.float64, device=self.device)
        grads = {}
        for name in self.owned:
            grad = grads[name] = self._gradient(name)
            n = grad.numel()
            if not n:
                continue
            if cuda and wide_denominator is None and grad.is_contiguous() and grad.dtype == torch.float32:
                blocks = (n + _NORM_BLOCK - 1) // _NORM_BLOCK
                _load_norm()[(blocks,)](grad, parts, inv, n, offset, _NORM_BLOCK)
                offset += blocks
            else:
                subtotal = _normalize_square_sum(grad, inv, wide_denominator)
                if cuda:
                    parts[offset].copy_(subtotal)
                    offset += 1
                else:
                    square.add_(subtotal)
        if cuda:
            square = parts[:offset].sum()
        self._next = 0
        for i in range(len(self._ready)):
            self._ready[i] = 0
        self._synthetic.clear()
        return grads, square.sqrt_().to(torch.float32)

    def gather_parameters(self):
        """Every rank already holds the updated parameters after replicated steps."""

    @torch.no_grad()
    def close(self):
        self._armed = False
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        while self._pending:
            self._retire()
        self._buffers.clear()
        self._synthetic.clear()


def _muon_direction(moment):
    flipped = moment.shape[0] > moment.shape[1]
    x = (moment.T if flipped else moment).to(torch.bfloat16)
    x.div_(torch.linalg.vector_norm(x) + 1e-7)
    for a, b, c in _NS:
        gram = x @ x.T
        poly = b * gram + (c * gram) @ gram
        x = a * x + poly @ x
    return (x.T if flipped else x).float().mul_(0.2 * sqrt(max(moment.shape)))


def _adam_direction(grad, m, v, clip_scale, m_correct, v_correct, eps):
    g = grad * clip_scale
    m.mul_(_BETA1).add_(g, alpha=1 - _BETA1)
    v.mul_(_BETA2).addcmul_(g, g, value=1 - _BETA2)
    return v.mul(v_correct).sqrt_().add_(eps).reciprocal_().mul_(m).mul_(m_correct)


def _apply_direction(p, direction, grad, rate, decay, *, cautious):
    if cautious:
        keep = ((direction > 0) & (grad > 0)) | ((direction < 0) & (grad < 0))
        fraction = keep.sum(dtype=torch.float32).div_(keep.numel()).clamp_min_(0.01)
        direction.masked_fill_(~keep, 0).div_(fraction)
    if decay:
        direction.add_(p, alpha=decay)
    p.sub_(direction.mul_(rate))


@lru_cache(maxsize=1)
def _load_adam():
    global _adam_tl
    import triton
    import triton.language as _adam_tl

    @triton.jit
    def _sign_match(a, b):
        return ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))

    @triton.jit
    def _direction(m, v, MC, VC, EPS: _adam_tl.constexpr):
        return (m * _adam_tl.load(MC)) / (_adam_tl.sqrt(v * _adam_tl.load(VC)) + EPS)

    @triton.jit
    def _adam_count(G, M, V, CLIP, MC, VC, COUNTS, N: _adam_tl.constexpr, EPS: _adam_tl.constexpr,
                    BLOCK: _adam_tl.constexpr):
        block = _adam_tl.program_id(0)
        i = block.to(_adam_tl.int64) * BLOCK + _adam_tl.arange(0, BLOCK)
        ok = i < N
        grad = _adam_tl.load(G + i, ok, other=0)
        g = grad * _adam_tl.load(CLIP)
        m = 0.9 * _adam_tl.load(M + i, ok, other=0) + 0.1 * g
        v = 0.95 * _adam_tl.load(V + i, ok, other=0) + 0.05 * (g * g)
        _adam_tl.store(M + i, m, ok)
        _adam_tl.store(V + i, v, ok)
        u = _direction(m, v, MC, VC, EPS)
        count = _adam_tl.sum((ok & _sign_match(u, grad)).to(_adam_tl.int32), 0)
        _adam_tl.store(COUNTS + block, count)

    @triton.jit
    def _adam_update(P, G, M, V, LR, MC, VC, KEEP,
                     N: _adam_tl.constexpr, LR_SCALE: _adam_tl.constexpr, EPS: _adam_tl.constexpr,
                     DECAY: _adam_tl.constexpr, BLOCK: _adam_tl.constexpr):
        i = _adam_tl.program_id(0).to(_adam_tl.int64) * BLOCK + _adam_tl.arange(0, BLOCK)
        ok = i < N
        p = _adam_tl.load(P + i, ok, other=0)
        grad = _adam_tl.load(G + i, ok, other=0)
        m = _adam_tl.load(M + i, ok, other=0)
        v = _adam_tl.load(V + i, ok, other=0)
        u = _direction(m, v, MC, VC, EPS)
        keep = _adam_tl.load(KEEP).to(_adam_tl.float32)
        fraction = _adam_tl.maximum(keep / N, 0.01)
        u = _adam_tl.where(_sign_match(u, grad), u / fraction, 0.0)
        if DECAY != 0:
            u += DECAY * p
        _adam_tl.store(P + i, p - (LR_SCALE * _adam_tl.load(LR)) * u, ok)

    return _adam_count, _adam_update


def _decay(record):
    return _DECAY * record.decay_scale if record.tensor.ndim == 2 and record.role not in ('norm', 'gate') else 0.0


def _nonnegative_scalar(value, name):
    valid = isinstance(value, Real) and not isinstance(value, bool)
    if not valid or not 0 <= value <= torch.finfo(torch.float32).max:
        raise ValueError(f'{name} must be a finite nonnegative FP32 scalar')
    return value


def _step_scalar(value, name, device, capturing):
    if isinstance(value, torch.Tensor):
        if (value.ndim != 0 or value.layout != torch.strided or value.dtype == torch.bool
                or value.is_complex() or value.is_quantized or value.device.type not in ('cpu', 'cuda')):
            raise ValueError(f'{name} must be a finite nonnegative FP32 scalar')
        if capturing and value.device != device:
            raise ValueError(f'{name} must be on the optimizer device during CUDA graph capture')
        if not capturing:
            _nonnegative_scalar(value.item(), name)
        return value.to(device=device, dtype=torch.float32)
    return torch.full((), _nonnegative_scalar(value, name), dtype=torch.float32, device=device)


class Optimizer:
    """Muon for hidden matrices; cautious AdamW for all other parameters."""

    def __init__(self, params, preset):
        self.params = _unique(params)
        self.muon_lr_scale = preset.muon_lr / preset.lr
        first = next(iter(self.params.values()), None)
        self.device = first.tensor.device if first is not None else torch.device('cpu')
        self.step_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.moments = {}
        for name, record in self.params.items():
            p = record.tensor
            muon = p.ndim == 2 and record.role == 'hidden'
            m = torch.zeros_like(p, dtype=torch.float32)
            self.moments[name] = (m,) if muon else (m, torch.zeros_like(m))

    @torch.no_grad()
    def step(self, grads, lr, grad_norm, *, clip=1.0):
        if not isinstance(grads, Mapping) or grads.keys() != self.params.keys():
            raise ValueError('Gradient names must match optimizer parameter ownership')
        for name, record in self.params.items():
            grad, p = grads[name], record.tensor
            if (not isinstance(grad, torch.Tensor) or grad.layout != torch.strided or grad.shape != p.shape
                    or grad.dtype != p.dtype or grad.device != p.device):
                raise ValueError(f'Gradient shape, dtype, device or layout differs for {name}')
        clip = _nonnegative_scalar(clip, 'Clip')
        capturing = (self.device.type == 'cuda' and (isinstance(lr, torch.Tensor) or isinstance(grad_norm, torch.Tensor))
                     and torch.cuda.is_current_stream_capturing())
        rate = _step_scalar(lr, 'Learning rate', self.device, capturing)
        norm = _step_scalar(grad_norm, 'Gradient norm', self.device, capturing)
        self.step_count.add_(1)
        if not self.params:
            return
        clip_scale = (clip / norm.clamp_min(torch.finfo(torch.float32).tiny)).clamp_max_(1.0)
        t = self.step_count.float()
        m_correct = (-torch.expm1(t * log(_BETA1))).reciprocal_()
        v_correct = (-torch.expm1(t * log(_BETA2))).reciprocal_()
        for name, record in self.params.items():
            p, grad = record.tensor, grads[name]
            state = self.moments[name]
            if not p.numel():
                continue
            decay = _decay(record)
            eps = _EPS * record.eps_scale
            if len(state) == 1:
                (m,) = state
                m.mul_(_BETA1).addcmul_(grad, clip_scale, value=1 - _BETA1)
                direction = _muon_direction(m)
                scale = self.muon_lr_scale * record.lr_scale
                _apply_direction(p, direction, grad, rate * scale, decay, cautious=False)
            elif p.is_cuda and p.dtype == torch.float32 and all(x.is_contiguous() for x in (p, grad, *state)):
                m, v = state
                count, update = _load_adam()
                n = p.numel()
                grid = ((n + _ADAM_BLOCK - 1) // _ADAM_BLOCK,)
                counts = torch.empty(grid, dtype=torch.int32, device=self.device)
                count[grid](grad, m, v, clip_scale, m_correct, v_correct, counts, n, eps, _ADAM_BLOCK)
                keep = counts.sum(dtype=torch.int64)
                update[grid](p, grad, m, v, rate, m_correct, v_correct, keep,
                             n, record.lr_scale, eps, decay, _ADAM_BLOCK)
            else:
                direction = _adam_direction(grad, *state, clip_scale, m_correct, v_correct, eps)
                _apply_direction(p, direction, grad, rate * record.lr_scale, decay, cautious=True)

    def state_dict(self):
        return {'optimizer': 'muon', 'step': self.step_count, 'moments': self.moments.copy()}
