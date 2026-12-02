"""FP32 optimizer state for ordinary leaf tensors and whole-matrix ownership."""

from functools import lru_cache
from math import log, sqrt

import torch

from .distributed import _unique

_BETA1, _BETA2 = 0.9, 0.95
_EPS, _DECAY, _MUON_LR = 1e-8, 0.1, 0.02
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


def _apply_direction(p, direction, grad, rate, decay, *, cautious, cwd):
    if cautious:
        keep = (direction * grad).gt_(0)
        direction.mul_(keep).div_(keep.mean().clamp_min_(0.01))
    if decay:
        if cwd:
            keep_decay = (direction * p).ge_(0)
            direction.addcmul_(p, keep_decay, value=decay)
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
    def _adam_update(P, G, M, V, LR, CLIP, MC, VC,
                     N: _adam_tl.constexpr, LR_SCALE: _adam_tl.constexpr, EPS: _adam_tl.constexpr,
                     DECAY: _adam_tl.constexpr, CWD: _adam_tl.constexpr, BLOCK: _adam_tl.constexpr):
        i = _adam_tl.program_id(0) * BLOCK + _adam_tl.arange(0, BLOCK)
        ok = i < N
        p = _adam_tl.load(P + i, ok, other=0)
        g = _adam_tl.load(G + i, ok, other=0) * _adam_tl.load(CLIP)
        m = 0.9 * _adam_tl.load(M + i, ok, other=0) + 0.1 * g
        v = 0.95 * _adam_tl.load(V + i, ok, other=0) + 0.05 * (g * g)
        u = (m * _adam_tl.load(MC)) / (_adam_tl.sqrt(v * _adam_tl.load(VC)) + EPS)
        if DECAY != 0:
            if CWD:
                u += _adam_tl.where(u * p >= 0, DECAY * p, 0.0)
            else:
                u += DECAY * p
        _adam_tl.store(M + i, m, ok)
        _adam_tl.store(V + i, v, ok)
        _adam_tl.store(P + i, p - (LR_SCALE * _adam_tl.load(LR)) * u, ok)

    return _adam_update


def optimizer_sm80_specs():
    """Yield Triton 3.1 ASTSource inputs without a CUDA context."""
    kernel = _load_adam()
    for n, lr_scale, eps, decay, cwd in (
        (317, 1.0, _EPS, 0.0, False),
        (32000 * 1600, 1.0, _EPS, _DECAY, False),
        (1600 * 6400, 0.5, _EPS / 2, 2 * _DECAY, True),
    ):
        yield kernel, dict.fromkeys(range(8), '*fp32'), dict(
            N=n, LR_SCALE=lr_scale, EPS=eps, DECAY=decay, CWD=cwd, BLOCK=_ADAM_BLOCK,
        ), {}


class Optimizer:
    """Update owned logical tensors in place using a scheduled auxiliary Adam LR.

    Muon/Polar use the same schedule multiplier at a 0.02 peak for hidden
    matrices. ``step_count`` and the FP32 moments keep stable storage across
    steps and checkpoint loads. Tensor LR and norm let CUDA graphs replay updates.
    """

    def __init__(self, params, preset):
        self.params = _unique(params)
        self.kind = preset.optimizer
        if self.kind not in ('adamw', 'muon', *_POLAR_STEPS):
            raise ValueError(f'Unknown optimizer: {self.kind}')
        self.cautious, self.cwd = preset.cautious, preset.cwd
        self.ngpt = preset.variant == 'ngpt'
        self.muon_lr_scale = _MUON_LR / preset.lr if self.kind != 'adamw' else 1.0
        first = next(iter(self.params.values()), None)
        self.device = first.tensor.device if first is not None else None
        self.step_count = torch.zeros((), dtype=torch.int64, device=self.device)
        self.moments = {}
        for name, record in self.params.items():
            p = record.tensor
            muon = self.kind != 'adamw' and p.ndim == 2 and record.role == 'hidden'
            m = torch.zeros_like(p, dtype=torch.float32)
            self.moments[name] = (m,) if muon else (m, torch.zeros_like(m))

    @torch.no_grad()
    def warmup(self):
        if self.device.type != 'cuda' or self.cautious:
            return
        update = _load_adam()
        # Launch one dummy block for each actual signature without touching any
        # master weight, step state, or moment before the first graph replay.
        buffers = [torch.zeros(_ADAM_BLOCK, device=self.device) for _ in range(4)]
        scalar = torch.ones((), device=self.device)
        seen = set()
        for name, record in self.params.items():
            if len(self.moments[name]) != 2:
                continue
            p = record.tensor
            decay = _DECAY * record.decay_scale if p.ndim == 2 and record.role not in ('norm', 'gate') and not self.ngpt else 0.0
            key = (p.numel(), record.lr_scale, _EPS * record.eps_scale, decay)
            if key not in seen:
                update[(1,)](*buffers, scalar, scalar, scalar, scalar, *key, self.cwd, _ADAM_BLOCK)
                seen.add(key)

    @torch.no_grad()
    def step(self, grads, lr, grad_norm, *, clip=1.0):
        self.step_count.add_(1)
        if not self.params:
            return
        rate = torch.as_tensor(lr, device=self.device, dtype=torch.float32)
        norm = torch.as_tensor(grad_norm, device=self.device, dtype=torch.float32)
        clip_scale = (clip / norm.clamp_min(torch.finfo(torch.float32).tiny)).clamp_max_(1.0)
        t = self.step_count.float()
        m_correct = (-torch.expm1(t * log(_BETA1))).reciprocal_()
        v_correct = (-torch.expm1(t * log(_BETA2))).reciprocal_()
        for name, record in self.params.items():
            p, grad = record.tensor, grads[name]
            state = self.moments[name]
            decay = _DECAY * record.decay_scale if p.ndim == 2 and record.role not in ('norm', 'gate') and not self.ngpt else 0.0
            eps = _EPS * record.eps_scale
            if len(state) == 1:
                (m,) = state
                m.mul_(_BETA1).addcmul_(grad, clip_scale, value=1 - _BETA1)
                direction = _polar_direction(m, self.kind)
                scale = self.muon_lr_scale * record.lr_scale
            elif p.is_cuda and not self.cautious and all(x.is_contiguous() for x in (p, grad, *state)):
                m, v = state
                update = _load_adam()
                n = p.numel()
                update[((n + _ADAM_BLOCK - 1) // _ADAM_BLOCK,)](
                    p, grad, m, v, rate, clip_scale, m_correct, v_correct,
                    n, record.lr_scale, eps, decay, self.cwd, _ADAM_BLOCK,
                )
                direction = None
            else:
                direction = _adam_direction(grad, *state, clip_scale, m_correct, v_correct, eps)
                scale = record.lr_scale
            if direction is not None:
                _apply_direction(p, direction, grad, rate * scale, decay, cautious=self.cautious, cwd=self.cwd)
            if self.ngpt and record.project_axis is not None:
                norm = torch.linalg.vector_norm(p, dim=record.project_axis, keepdim=True)
                p.div_(norm.clamp_min_(torch.finfo(torch.float32).tiny))

    def state_dict(self):
        return {'optimizer': self.kind, 'step': self.step_count, 'moments': self.moments.copy()}

    @torch.no_grad()
    def load_state_dict(self, state):
        if state['optimizer'] != self.kind or state['moments'].keys() != self.moments.keys():
            raise ValueError('Optimizer type or parameter ownership differs from checkpoint')
        for name, moments in self.moments.items():
            saved = state['moments'][name]
            if len(moments) != len(saved) or any(x.shape != y.shape or x.dtype != y.dtype for x, y in zip(moments, saved)):
                raise ValueError(f'Optimizer checkpoint moments differ for {name}')
        self.step_count.copy_(state['step'])
        for name, moments in self.moments.items():
            for dst, src in zip(moments, state['moments'][name], strict=True):
                dst.copy_(src)
