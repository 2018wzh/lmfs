from collections import deque
from functools import partial
from math import log, sqrt

import torch
import torch.distributed as dist
import triton
import triton.language as tl


_BUCKET_ELEMS = (25 << 20) // 4
_NORM_BLOCK = 1024
_ADAM_BLOCK = 512
_BETA1, _BETA2 = 0.9, 0.95
_EPS, _DECAY = 1e-8, 0.1
_NEWTON_SCHULZ = ((3.4445, -4.7750, 2.0315),) * 5


@triton.jit(do_not_specialize=['INV', 'N', 'OFFSET'])
def norm_kernel(G, PARTS, INV, N, OFFSET, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    idx = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < N
    grad = tl.load(G + idx, valid, other=0) * INV
    tl.store(G + idx, grad, valid)
    wide = grad.to(tl.float64)
    tl.store(PARTS + OFFSET + block, tl.sum(wide * wide, 0))


@triton.jit
def adam_update_kernel(P, G, M, V, LR, CLIP, MC, VC,
                       N: tl.constexpr, EPS: tl.constexpr, DECAY: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < N
    param = tl.load(P + idx, valid, other=0)
    grad = tl.load(G + idx, valid, other=0) * tl.load(CLIP)
    m = 0.9 * tl.load(M + idx, valid, other=0) + 0.1 * grad
    v = 0.95 * tl.load(V + idx, valid, other=0) + 0.05 * (grad * grad)
    tl.store(M + idx, m, valid)
    tl.store(V + idx, v, valid)
    update = (m * tl.load(MC)) / (tl.sqrt(v * tl.load(VC)) + EPS)
    if DECAY != 0:
        update += DECAY * param
    tl.store(P + idx, param - tl.load(LR) * update, valid)


def _make_buckets(params):
    slots, width = [], 0
    for name, param in reversed(params.items()):
        numel = param.numel()
        if slots and width + numel > _BUCKET_ELEMS:
            yield tuple(slots), width
            slots, width = [], 0
        slots.append((name, width, numel))
        width += numel
    if slots:
        yield tuple(slots), width


class GradientReducer:
    def __init__(self, params):
        self.params = params
        self.device = next(iter(params.values())).device
        self._buckets = tuple(_make_buckets(params))
        self._norm_tiles = sum((param.numel() + _NORM_BLOCK - 1) // _NORM_BLOCK for param in params.values())
        self._buffers = [None, None]
        self._pending = deque()
        self._next = 0
        self._armed = False
        self._ready = [0] * len(self._buckets)
        self._hooks = [
            params[name].register_post_accumulate_grad_hook(partial(self._arrived, i))
            for i, (slots, _) in enumerate(self._buckets)
            for name, _, _ in slots
        ]

    def begin(self):
        self._armed = False
        self._next = 0
        for i in range(len(self._ready)):
            self._ready[i] = 0
        for param in self.params.values():
            param.grad = None

    def final_microbatch(self):
        self._armed = True

    def _arrived(self, bucket_id, _):
        if not self._armed:
            return
        self._ready[bucket_id] += 1
        # Launch in reverse registration order so both ranks issue identical NCCL calls.
        while self._next < len(self._buckets) and self._ready[self._next] == len(self._buckets[self._next][0]):
            self._launch()

    def _buffer(self, slot, size):
        buf = self._buffers[slot]
        if buf is None or buf.numel() < size:
            buf = self._buffers[slot] = torch.empty(size, dtype=torch.float32, device=self.device)
        return buf[:size]

    @torch.no_grad()
    def _launch(self):
        if len(self._pending) == 2:
            self._retire()
        i = self._next
        self._next += 1
        slots, width = self._buckets[i]
        first_grad = self.params[slots[0][0]].grad
        if len(slots) == 1 and first_grad.is_contiguous():
            work = dist.all_reduce(first_grad.view(-1), op=dist.ReduceOp.SUM, async_op=True)
            self._pending.append((work, None, ()))
        else:
            flat = self._buffer(i & 1, width)
            for name, offset, size in slots:
                param = self.params[name]
                flat.narrow(0, offset, size).view(param.shape).copy_(param.grad)
            work = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True)
            self._pending.append((work, flat, slots))

    def _retire(self):
        work, flat, slots = self._pending.popleft()
        work.wait()
        for name, offset, size in slots:
            param = self.params[name]
            param.grad.copy_(flat.narrow(0, offset, size).view(param.shape))

    @torch.no_grad()
    def finish(self, denominator):
        inv = 1.0 / denominator
        self._armed = False
        while self._next < len(self._buckets):
            self._launch()
        while self._pending:
            self._retire()
        parts = torch.empty(self._norm_tiles, dtype=torch.float64, device=self.device)
        offset = 0
        grads = {}
        for name, param in self.params.items():
            grad = grads[name] = param.grad
            numel = grad.numel()
            blocks = (numel + _NORM_BLOCK - 1) // _NORM_BLOCK
            norm_kernel[(blocks,)](grad, parts, inv, numel, offset, _NORM_BLOCK)
            offset += blocks
        self._next = 0
        for i in range(len(self._ready)):
            self._ready[i] = 0
        return grads, parts[:offset].sum().sqrt_().to(torch.float32)

    @torch.no_grad()
    def close(self):
        self._armed = False
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        while self._pending:
            self._retire()
        self._buffers = [None, None]


def _muon_direction(momentum):
    flipped = momentum.shape[0] > momentum.shape[1]
    x = (momentum.T if flipped else momentum).to(torch.bfloat16)
    x.div_(torch.linalg.vector_norm(x) + 1e-7)
    for a, b, c in _NEWTON_SCHULZ:
        gram = x @ x.T
        x = a * x + (b * gram + (c * gram) @ gram) @ x
    return (x.T if flipped else x).float().mul_(0.2 * sqrt(max(momentum.shape)))


class Optimizer:
    def __init__(self, params, hidden_names, muon_lr_scale):
        self.params = params
        self.muon_lr_scale = muon_lr_scale
        self.device = next(iter(params.values())).device
        self.step_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.moments = {
            name: (torch.zeros_like(param),) if name in hidden_names else (torch.zeros_like(param), torch.zeros_like(param))
            for name, param in params.items()
        }

    @torch.no_grad()
    def step(self, grads, lr, grad_norm, *, clip=1.0):
        rate = torch.full((), lr, dtype=torch.float32, device=self.device)
        norm = torch.full((), grad_norm, dtype=torch.float32, device=self.device)
        self.step_count.add_(1)
        clip_scale = (clip / norm.clamp_min(torch.finfo(torch.float32).tiny)).clamp_max_(1.0)
        t = self.step_count.float()
        m_corr = (-torch.expm1(t * log(_BETA1))).reciprocal_()
        v_corr = (-torch.expm1(t * log(_BETA2))).reciprocal_()
        for name, param in self.params.items():
            grad = grads[name]
            state = self.moments[name]
            decay = _DECAY if param.ndim == 2 else 0.0
            if len(state) == 1:
                (m,) = state
                m.mul_(_BETA1).addcmul_(grad, clip_scale, value=1 - _BETA1)
                update = _muon_direction(m)
                update.add_(param, alpha=decay)
                param.sub_(update.mul_(rate * self.muon_lr_scale))
            else:
                m, v = state
                numel = param.numel()
                adam_update_kernel[((numel + _ADAM_BLOCK - 1) // _ADAM_BLOCK,)](
                    param, grad, m, v, rate, clip_scale, m_corr, v_corr, numel, _EPS, decay, _ADAM_BLOCK,
                )

    def state_dict(self):
        return {'optimizer': 'muon', 'step': self.step_count, 'moments': self.moments.copy()}
