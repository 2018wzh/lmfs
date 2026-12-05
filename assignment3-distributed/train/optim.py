"""FP32 optimizer state for ordinary leaf tensors and whole-matrix ownership."""

from collections.abc import Mapping
from functools import lru_cache
from math import log, sqrt
from numbers import Real

import torch

from ..research.depth import unit_norm
from .distributed import _NORM_BLOCK, _load_norm, _unique

_BETA1, _BETA2 = 0.9, 0.95
_EPS, _DECAY = 1e-8, 0.1
_NS = ((3.4445, -4.7750, 2.0315),) * 5
# Amsel et al., The Polar Express, Appendix A, arXiv:2505.16932v5.
_POLAR = tuple((a / 1.01, b / 1.01**3, c / 1.01**5) for a, b, c in (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
))
_POLAR_STEPS = {'polar3': 3, 'polar4': 4, 'polar5': 5}
_ADAM_BLOCK = 512


def _polar_direction(moment, kind):
    flipped = moment.shape[0] > moment.shape[1]
    x = (moment.T if flipped else moment).to(torch.bfloat16)
    if kind == 'muon':
        coeffs = _NS
        x.div_(torch.linalg.vector_norm(x) + 1e-7)
    else:
        coeffs = _POLAR[:_POLAR_STEPS[kind]]
        x.div_(1.01 * torch.linalg.vector_norm(x) + 1e-7)
    for a, b, c in coeffs:
        gram = x @ x.T
        poly = b * gram + (c * gram) @ gram
        x = a * x + poly @ x
    return (x.T if flipped else x).float().mul_(0.2 * sqrt(max(moment.shape)))


def _adam_direction(grad, m, v, clip_scale, m_correct, v_correct, eps):
    g = grad * clip_scale
    m.mul_(_BETA1).add_(g, alpha=1 - _BETA1)
    v.mul_(_BETA2).addcmul_(g, g, value=1 - _BETA2)
    return v.mul(v_correct).sqrt_().add_(eps).reciprocal_().mul_(m).mul_(m_correct)


def _same_sign(a, b):
    return ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))


def _apply_direction(p, direction, grad, rate, decay, *, cautious, cwd):
    if cautious:
        keep = _same_sign(direction, grad)
        fraction = keep.sum(dtype=torch.float32).div_(keep.numel()).clamp_min_(0.01)
        direction.masked_fill_(~keep, 0).div_(fraction)
    if decay:
        if cwd:
            keep_decay = (direction == 0) | (p == 0) | _same_sign(direction, p)
            direction.add_(torch.where(keep_decay, p, 0), alpha=decay)
        else:
            direction.add_(p, alpha=decay)
    p.sub_(direction.mul_(rate))


@lru_cache(maxsize=1)
def _load_adam():
    # Keeping Triton lazy makes the Windows CPU training import independent of it.
    global _adam_tl
    import triton
    import triton.language as _adam_tl

    @triton.jit
    def _sign_match(a, b):
        return ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))

    @triton.jit
    def _updated_moments(G, M, V, CLIP, i, ok):
        grad = _adam_tl.load(G + i, ok, other=0)
        g = grad * _adam_tl.load(CLIP)
        m = 0.9 * _adam_tl.load(M + i, ok, other=0) + 0.1 * g
        v = 0.95 * _adam_tl.load(V + i, ok, other=0) + 0.05 * (g * g)
        _adam_tl.store(M + i, m, ok)
        _adam_tl.store(V + i, v, ok)
        return grad, m, v

    @triton.jit
    def _direction(m, v, MC, VC, EPS: _adam_tl.constexpr):
        return (m * _adam_tl.load(MC)) / (_adam_tl.sqrt(v * _adam_tl.load(VC)) + EPS)

    @triton.jit
    def _adam_count(G, M, V, CLIP, MC, VC, COUNTS, N: _adam_tl.constexpr, EPS: _adam_tl.constexpr,
                    BLOCK: _adam_tl.constexpr):
        block = _adam_tl.program_id(0)
        i = block.to(_adam_tl.int64) * BLOCK + _adam_tl.arange(0, BLOCK)
        ok = i < N
        grad, m, v = _updated_moments(G, M, V, CLIP, i, ok)
        u = _direction(m, v, MC, VC, EPS)
        count = _adam_tl.sum((ok & _sign_match(u, grad)).to(_adam_tl.int32), 0)
        _adam_tl.store(COUNTS + block, count)

    @triton.jit
    def _adam_update(P, G, M, V, LR, CLIP, MC, VC, KEEP,
                     N: _adam_tl.constexpr, LR_SCALE: _adam_tl.constexpr, EPS: _adam_tl.constexpr,
                     DECAY: _adam_tl.constexpr, CWD: _adam_tl.constexpr, CAUTIOUS: _adam_tl.constexpr,
                     BLOCK: _adam_tl.constexpr):
        i = _adam_tl.program_id(0).to(_adam_tl.int64) * BLOCK + _adam_tl.arange(0, BLOCK)
        ok = i < N
        p = _adam_tl.load(P + i, ok, other=0)
        if CAUTIOUS:
            grad = _adam_tl.load(G + i, ok, other=0)
            m = _adam_tl.load(M + i, ok, other=0)
            v = _adam_tl.load(V + i, ok, other=0)
        else:
            grad, m, v = _updated_moments(G, M, V, CLIP, i, ok)
        u = _direction(m, v, MC, VC, EPS)
        if CAUTIOUS:
            keep = _adam_tl.load(KEEP).to(_adam_tl.float32)
            fraction = _adam_tl.maximum(keep / N, 0.01)
            u = _adam_tl.where(_sign_match(u, grad), u / fraction, 0.0)
        if DECAY != 0:
            if CWD:
                keep_decay = (u == 0) | (p == 0) | _sign_match(u, p)
                u += _adam_tl.where(keep_decay, DECAY * p, 0.0)
            else:
                u += DECAY * p
        _adam_tl.store(P + i, p - (LR_SCALE * _adam_tl.load(LR)) * u, ok)

    return _adam_count, _adam_update


def optimizer_sm80_specs():
    """Yield Triton 3.1 ASTSource inputs without a CUDA context."""
    yield _load_norm(), {0: '*fp32', 1: '*fp64', 2: 'fp32', 3: 'i32', 4: 'i32'}, dict(BLOCK=_NORM_BLOCK), {}
    count, update = _load_adam()
    for n, lr_scale, eps, decay, cwd, cautious in (
        (317, 1.0, _EPS, 0.0, False, False),
        (32000 * 1600, 1.0, _EPS, _DECAY, False, False),
        (1600 * 6400, 0.5, _EPS / 2, 2 * _DECAY, True, False),
        (317, 1.0, _EPS, 0.0, False, True),
        (579, 0.7, _EPS * 2, 1.4 * _DECAY, True, True),
        (32000 * 1600, 1.0, _EPS, _DECAY, False, True),
    ):
        if cautious:
            yield count, {**dict.fromkeys(range(6), '*fp32'), 6: '*i32'}, dict(N=n, EPS=eps, BLOCK=_ADAM_BLOCK), {}
        yield update, {**dict.fromkeys(range(8), '*fp32'), 8: '*i64' if cautious else '*fp32'}, dict(
            N=n, LR_SCALE=lr_scale, EPS=eps, DECAY=decay, CWD=cwd, CAUTIOUS=cautious, BLOCK=_ADAM_BLOCK,
        ), {}


def _decay(record, ngpt):
    return _DECAY * record.decay_scale if record.tensor.ndim == 2 and record.role not in ('norm', 'gate') and not ngpt else 0.0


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
        # The graph caller decides whether to replay the isolated optimizer graph.
        if not capturing:
            _nonnegative_scalar(value.item(), name)
        return value.to(device=device, dtype=torch.float32)
    return torch.full((), _nonnegative_scalar(value, name), dtype=torch.float32, device=device)


def _saved_like(saved, reference):
    return (isinstance(saved, torch.Tensor) and saved.shape == reference.shape and saved.dtype == reference.dtype
            and saved.layout == torch.strided and saved.device.type in ('cpu', 'cuda'))


class Optimizer:
    """Update owned logical tensors in place using a scheduled auxiliary Adam LR.

    Muon/Polar use the same schedule multiplier with a separate hidden-matrix
    peak LR. Cautious masking applies only to AdamW directions. The step counter
    and FP32 moments keep stable storage across updates and checkpoint loads.
    Tensor LR and norm let CUDA graphs replay updates.
    """

    def __init__(self, params, preset):
        self.params = _unique(params)
        self.kind = preset.optimizer
        if self.kind not in ('adamw', 'muon', *_POLAR_STEPS):
            raise ValueError(f'Unknown optimizer: {self.kind}')
        self.cautious, self.cwd = preset.cautious, preset.cwd
        self.ngpt = preset.variant == 'ngpt'
        self.muon_lr_scale = preset.muon_lr / preset.lr if self.kind != 'adamw' else 1.0
        first = next(iter(self.params.values()), None)
        self.device = first.tensor.device if first is not None else torch.device('cpu')
        self.step_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.moments = {}
        for name, record in self.params.items():
            p = record.tensor
            muon = self.kind != 'adamw' and p.ndim == 2 and record.role == 'hidden'
            m = torch.zeros_like(p, dtype=torch.float32)
            self.moments[name] = (m,) if muon else (m, torch.zeros_like(m))

    @torch.no_grad()
    def warmup(self):
        if self.device.type != 'cuda':
            return
        count, update = _load_adam()
        # Launch one dummy block for each actual signature without touching any
        # master weight, step state, or moment before the first graph replay.
        buffers = [torch.zeros(_ADAM_BLOCK, device=self.device) for _ in range(4)]
        scalar = torch.ones((), device=self.device)
        counts = torch.empty(1, dtype=torch.int32, device=self.device) if self.cautious else None
        seen = set()
        for name, record in self.params.items():
            p = record.tensor
            if len(self.moments[name]) != 2 or not p.numel() or p.dtype != torch.float32 or not p.is_contiguous():
                continue
            key = (p.numel(), record.lr_scale, _EPS * record.eps_scale, _decay(record, self.ngpt))
            if key not in seen:
                keep = scalar
                if self.cautious:
                    count[(1,)](*buffers[1:], scalar, scalar, scalar, counts, key[0], key[2], _ADAM_BLOCK)
                    keep = counts.sum(dtype=torch.int64)
                update[(1,)](*buffers, scalar, scalar, scalar, scalar, keep, *key, self.cwd, self.cautious, _ADAM_BLOCK)
                seen.add(key)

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
            decay = _decay(record, self.ngpt)
            eps = _EPS * record.eps_scale
            if len(state) == 1:
                (m,) = state
                m.mul_(_BETA1).addcmul_(grad, clip_scale, value=1 - _BETA1)
                direction = _polar_direction(m, self.kind)
                scale = self.muon_lr_scale * record.lr_scale
            elif p.is_cuda and p.dtype == torch.float32 and all(x.is_contiguous() for x in (p, grad, *state)):
                m, v = state
                count, update = _load_adam()
                n = p.numel()
                grid = ((n + _ADAM_BLOCK - 1) // _ADAM_BLOCK,)
                keep = rate
                if self.cautious:
                    counts = torch.empty(grid, dtype=torch.int32, device=self.device)
                    count[grid](grad, m, v, clip_scale, m_correct, v_correct, counts, n, eps, _ADAM_BLOCK)
                    keep = counts.sum(dtype=torch.int64)
                update[grid](
                    p, grad, m, v, rate, clip_scale, m_correct, v_correct, keep,
                    n, record.lr_scale, eps, decay, self.cwd, self.cautious, _ADAM_BLOCK,
                )
                direction = None
            else:
                direction = _adam_direction(grad, *state, clip_scale, m_correct, v_correct, eps)
                scale = record.lr_scale
            if direction is not None:
                _apply_direction(p, direction, grad, rate * scale, decay,
                                 cautious=self.cautious and len(state) == 2, cwd=self.cwd)
            if self.ngpt and record.project_axis is not None:
                p.copy_(unit_norm(p, dim=record.project_axis))

    def state_dict(self):
        return {'optimizer': self.kind, 'step': self.step_count, 'moments': self.moments.copy()}

    def validate_state_dict(self, state):
        """Check checkpoint schema and ownership without changing optimizer storage."""
        if not isinstance(state, Mapping) or state.keys() != {'optimizer', 'step', 'moments'}:
            raise ValueError('Invalid optimizer checkpoint schema')
        saved_moments = state['moments']
        if (not isinstance(state['optimizer'], str) or state['optimizer'] != self.kind
                or not isinstance(saved_moments, Mapping) or saved_moments.keys() != self.moments.keys()):
            raise ValueError('Optimizer type or parameter ownership differs from checkpoint')
        step = state['step']
        if not _saved_like(step, self.step_count) or step.item() < 0:
            raise ValueError('Invalid optimizer checkpoint step')
        for name, moments in self.moments.items():
            saved = saved_moments[name]
            if (not isinstance(saved, (tuple, list)) or len(moments) != len(saved)
                    or any(not _saved_like(src, dst) for dst, src in zip(moments, saved))):
                raise ValueError(f'Optimizer checkpoint moments differ for {name}')

    @torch.no_grad()
    def load_state_dict(self, state):
        self.validate_state_dict(state)
        self.step_count.copy_(state['step'])
        for name, moments in self.moments.items():
            for dst, src in zip(moments, state['moments'][name], strict=True):
                dst.copy_(src)
