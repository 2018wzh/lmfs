import math
from functools import lru_cache

import torch

from ..parallel.attention_kernels import flash_backward, flash_forward
from ..segments import continuous_segments
from .int8_gemm import grouped_int8_mm, grouped_int8_sm80_specs


def _work_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def linear(x, weight):
    """Bias-free [out,in] projection. CUDA uses BF16 products and FP32 dW."""
    if x.is_cuda:
        return _BF16Linear.apply(x.to(torch.bfloat16), weight)
    return x @ weight.T


class _BF16Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        w = weight.to(torch.bfloat16)
        ctx.save_for_backward(x, w)
        return x @ w.T

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx = dy @ w if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:
            dw = torch.empty(w.shape, device=w.device, dtype=torch.float32)
            _bf16_mm(dy.reshape(-1, w.shape[0]).T, x.reshape(-1, w.shape[1]), dw, add=False)
        return dx, dw


def int8_linear(x, weight, *, int8_dw=False):
    """Block INT8 forward and dX, with BF16 or block INT8 products for FP32 dW."""
    return _BlockInt8Linear.apply(x, weight, int8_dw)


class _BlockInt8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, int8_dw):
        x2 = x.reshape(-1, weight.shape[1])
        ctx.save_for_backward(x2 if ctx.needs_input_grad[1] else None,
                              weight if ctx.needs_input_grad[0] else None)
        ctx.input_shape, ctx.int8_dw = x.shape, int8_dw
        return grouped_int8_mm(x2, weight, out_dtype=x.dtype).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.shape[-1])
        dx = dw = None
        if weight is not None:
            dx = grouped_int8_mm(dy2, weight.T, out_dtype=dy.dtype).reshape(ctx.input_shape)
        if x is not None:
            if ctx.int8_dw:
                dw = grouped_int8_mm(dy2.T, x.T, out_dtype=torch.float32)
            elif x.is_cuda:
                dw = torch.empty((dy2.shape[1], x.shape[1]), device=x.device, dtype=torch.float32)
                _bf16_mm(dy2.to(torch.bfloat16).T, x.to(torch.bfloat16), dw, add=False)
            else:
                # CPU reference: round operands to BF16 without rounding the FP32 result.
                dw = dy2.bfloat16().float().T @ x.bfloat16().float()
        return dx, dw, None


def rms_norm(x, weight=None, eps=1e-5):
    """Normalize the last axis, with optional [D] or [..., H, D] per-head gain [H,D]."""
    if weight is not None and (weight.device != x.device or
                               not ((weight.ndim == 1 and weight.shape == x.shape[-1:]) or
                                    (x.ndim >= 2 and weight.ndim == 2 and weight.shape == x.shape[-2:]))):
        raise ValueError('RMS gain must be [D] or [H,D] on the input device')
    if x.is_cuda and x.numel():
        return _RMS.apply(x.contiguous(), weight.contiguous() if weight is not None else None, eps)
    xf = x.to(_work_dtype(x))
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight
    return y.to(x.dtype)


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        fwd, _, _ = _training_jit()['rms']
        d = x.shape[-1]
        rows = x.numel() // d
        heads = weight.shape[0] if weight is not None and weight.ndim == 2 else 1
        out = torch.empty_like(x)
        rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
        with torch.cuda.device(x.device):
            fwd[(rows,)](x, weight if weight is not None else x, out, rstd,
                         D=d, HEADS=heads, WEIGHT=weight is not None, EPS=eps, BLOCK=_pow2(d))
        ctx.save_for_backward(x, weight, rstd)
        ctx.heads = heads
        return out

    @staticmethod
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        _, bwd, gain = _training_jit()['rms']
        dy = dy.contiguous()
        d, heads = x.shape[-1], ctx.heads
        rows = x.numel() // d
        dw, dx = None, None
        with torch.cuda.device(x.device):
            if ctx.needs_input_grad[0]:
                dx = torch.empty_like(x)
                bwd[(rows,)](x, weight if weight is not None else x, dy, rstd, dx,
                             D=d, HEADS=heads, WEIGHT=weight is not None, BLOCK=_pow2(d))
            if ctx.needs_input_grad[1]:
                groups = rows // heads
                partial = torch.empty((_ceil(groups, 32), heads, d), dtype=torch.float32, device=x.device)
                gain[(_ceil(groups, 32), heads, _ceil(d, 64))](x, dy, rstd, partial,
                                                              D=d, HEADS=heads, GROUPS=groups)
                dw = partial.sum(0).reshape_as(weight)
        return dx, dw, None


def rope(x, cos, sin):
    """Rotate interleaved pairs in [B,T,H,D], using [T,D/2] trig tables."""
    if (x.ndim != 4 or x.shape[-1] % 2 or cos.shape != (x.shape[1], x.shape[-1] // 2)
            or sin.shape != cos.shape or cos.device != x.device or sin.device != x.device):
        raise ValueError('RoPE expects [B,T,H,D] with even D and [T,D/2] tables on the input device')
    if x.is_cuda and x.numel() and not (cos.requires_grad or sin.requires_grad):
        return _RoPE.apply(x.contiguous(), cos.contiguous(), sin.contiguous())
    cos, sin = cos[:, None, :], sin[:, None, :]
    xe, xo = x[..., ::2], x[..., 1::2]
    return torch.stack((xe * cos - xo * sin, xe * sin + xo * cos), dim=-1).flatten(-2).to(x.dtype)


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _rotate(x, cos, sin, inverse=False)

    @staticmethod
    def backward(ctx, dy):
        return _rotate(dy.contiguous(), *ctx.saved_tensors, inverse=True), None, None


def _rotate(x, cos, sin, *, inverse):
    kernel = _training_jit()['rope']
    _, t, h, d = x.shape
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        kernel[(_ceil(x.numel(), 256),)](x, cos, sin, out, x.numel(), T=t, H=h, D=d, INVERSE=inverse)
    return out


def swiglu(gate, value):
    if gate.shape != value.shape or gate.device != value.device or gate.dtype != value.dtype:
        raise ValueError('SwiGLU inputs must share shape, dtype, and device')
    if gate.is_cuda and gate.numel():
        return _Activation.apply(gate.contiguous(), value.contiguous(), 'swiglu')
    x, v = gate.to(_work_dtype(gate)), value.to(_work_dtype(value))
    return (x * x.sigmoid() * v).to(gate.dtype)


def relu2(x):
    if x.is_cuda:
        return _Activation.apply(x.contiguous(), None, 'relu2')
    return x.clamp_min(0).square()


def gelu(x):
    if x.is_cuda:
        return _Activation.apply(x.contiguous(), None, 'gelu')
    return x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))


class _Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, value, kind):
        ctx.save_for_backward(x, value)
        ctx.kind = kind
        out = torch.empty_like(x)
        kernel = _training_jit()['activation']
        with torch.cuda.device(x.device):
            kernel[(_ceil(x.numel(), 256),)](x, value if value is not None else x, x, out, out,
                                           x.numel(), KIND=kind, BACKWARD=False)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, value = ctx.saved_tensors
        dx = torch.empty_like(x)
        dv = torch.empty_like(value) if value is not None else None
        kernel = _training_jit()['activation']
        with torch.cuda.device(x.device):
            kernel[(_ceil(x.numel(), 256),)](x, value if value is not None else x, dy.contiguous(), dx,
                                           dv if dv is not None else dx, x.numel(), KIND=ctx.kind, BACKWARD=True)
        return dx, dv, None


def _op_doc_segments(docs, shape, device, presegmented):
    if docs is not None and (docs.shape != shape or docs.device != device
                             or docs.dtype not in (torch.int32, torch.int64)):
        raise ValueError('document IDs must be int32 or int64 [B,T] on the input device')
    return docs if presegmented else continuous_segments(docs)


def causal_conv(x, weight, docs=None, *, dilation=1, presegmented=False):
    """Causal depthwise filtering of [B,T,D], with [lag,D] coefficients."""
    segments = _op_doc_segments(docs, x.shape[:2], x.device, presegmented)
    return _CausalConv.apply(x, weight, segments, dilation)


class _CausalConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, docs, dilation):
        ctx.save_for_backward(x, weight, docs)
        ctx.dilation = dilation
        xf = x.to(_work_dtype(x))
        y = xf * weight[0]
        taps = min(weight.shape[0], (x.shape[1] - 1) // dilation + 1)
        for tap in range(1, taps):
            lag = tap * dilation
            source = xf[:, :-lag]
            if docs is not None:
                source = source.masked_fill((docs[:, lag:] != docs[:, :-lag])[..., None], 0)
            y[:, lag:].addcmul_(source, weight[tap])
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, weight, docs = ctx.saved_tensors
        xf, dy = x.to(_work_dtype(x)), dy.to(_work_dtype(x))
        dx = dy * weight[0]
        dw = torch.zeros_like(weight)
        dw[0] = (dy * xf).sum(dim=(0, 1))
        taps = min(weight.shape[0], (x.shape[1] - 1) // ctx.dilation + 1)
        for tap in range(1, taps):
            lag = tap * ctx.dilation
            local = dy[:, lag:]
            if docs is not None:
                local = local.masked_fill((docs[:, lag:] != docs[:, :-lag])[..., None], 0)
            dx[:, :-lag].addcmul_(local, weight[tap])
            dw[tap] = (local * xf[:, :-lag]).sum(dim=(0, 1))
        return dx.to(x.dtype), dw, None, None


def attention(q, k, v, *, window=0, docs=None, scale=None, presegmented=False):
    """Causal [B,Hq,T,D] attention with contiguous groups sharing one KV head."""
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError('expected q [B,Hq,T,D], k and v [B,Hkv,T,D]')
    b, hq, t, d = q.shape
    docs = _op_doc_segments(docs, (b, t), q.device, presegmented)
    if q.is_cuda:
        return _Flash.apply(q, k, v, docs, window, scale)
    hk = k.shape[1]
    if min(b, hq, hk, t, d) <= 0 or hq % hk or (k.shape[0], *k.shape[2:]) != (b, t, d):
        raise ValueError('incompatible attention dimensions (require Hq divisible by Hkv)')
    if not isinstance(window, int) or window < 0:
        raise ValueError('attention window must be a nonnegative integer')
    groups = hq // hk
    q = q.reshape(b, hk, groups, t, d)
    scale = d ** -0.5 if scale is None else scale
    positions = torch.arange(t, device=q.device)
    out = []
    for start in range(0, t, 128):
        end = min(start + 128, t)
        begin_k = max(0, start + 1 - window) if window else 0
        delta = positions[start:end, None] - positions[None, begin_k:end]
        keep = delta >= 0
        if window:
            keep &= delta < window
        if docs is not None:
            keep = (keep & (docs[:, start:end, None] == docs[:, None, begin_k:end]))[:, None, None]
        scores = torch.einsum('bhgtd,bhsd->bhgts', q[..., start:end, :], k[..., begin_k:end, :]) * scale
        scores = scores.to(_work_dtype(scores)).masked_fill(~keep, -torch.inf)
        p = (scores - scores.amax(-1, keepdim=True)).exp()
        p = (p / p.sum(-1, keepdim=True)).to(v.dtype)
        out.append(torch.einsum('bhgts,bhsd->bhgtd', p, v[..., begin_k:end, :]))
    result = out[0] if len(out) == 1 else torch.cat(out, dim=-2)
    return result.reshape(b, hq, t, d)


class _Flash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, docs, window, scale):
        out, tape = flash_forward(q, k, v, causal=True, window=window, docs=docs, scale=scale, presegmented=True)
        *tensors, ctx.meta = tape
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, dy):
        return *flash_backward(dy, (*ctx.saved_tensors, ctx.meta), match_qkv_dtype=True), None, None, None


def _cap(raw, cap, scale):
    raw = raw.to(_work_dtype(raw))
    if scale != 1:
        raw = raw * scale
    if cap:
        tanh = (raw / cap).tanh()
        return tanh * cap, tanh
    return raw, None


def _ce_rows(raw, targets, start, cap, scale):
    z, _ = _cap(raw, cap, scale)
    max_z = z.amax(-1)
    denom = (z - max_z[:, None]).exp().sum(-1)
    relative = targets - start
    present = (relative >= 0) & (relative < z.shape[1])
    picked = z.gather(1, relative.clamp(0, z.shape[1] - 1)[:, None]).squeeze(1)
    return max_z, denom, picked, present


def _ce_gradient(raw, targets, dy, max_z, denom, start, cap, scale):
    z, tanh = _cap(raw, cap, scale)
    classes = torch.arange(start, start + z.shape[1], device=z.device)
    p = (z - max_z[:, None]).exp() / denom[:, None]
    p = p - (targets[:, None] == classes).to(p.dtype)
    if tanh is not None:
        p = p * (1 - tanh.square())
    return torch.where(targets[:, None] >= 0, p * (dy[:, None] * scale), 0).to(raw.dtype)


def _check_targets(targets, vocab, *, ignore=False):
    if targets.dtype not in (torch.int32, torch.int64):
        raise ValueError('targets must be integer class IDs')
    if not targets.numel():
        return
    lo, hi = torch.aminmax(targets)
    message = f'targets must be class IDs in [0, {vocab})' + (' or -1' if ignore else '')
    lower = -1 if ignore else 0
    if targets.is_cuda:
        valid = (lo >= lower) & (hi.to(torch.int64) < vocab)
        with torch.cuda.device(targets.device):
            if torch.cuda.is_current_stream_capturing():
                torch._assert_async(valid, message)
                return
        if not bool(valid):
            raise ValueError(message)
    elif int(lo) < lower or int(hi) >= vocab:
        raise ValueError(message)


def _validate_ce(targets, raw, vocab, cap, validated):
    if targets.dtype not in (torch.int32, torch.int64) or targets.device != raw.device:
        raise ValueError('linear CE targets must be integer class IDs on the input device')
    if not math.isfinite(cap) or cap < 0:
        raise ValueError('CE softcap must be finite and nonnegative')
    if not validated:
        _check_targets(targets, vocab, ignore=True)


def _flatten_targets(targets):
    return targets.reshape(-1).to(torch.int64).contiguous()


def nll_from_logits(raw, targets, *, cap=0., scale=1., _validated_targets=False):
    """Compute per-token NLL from unscaled logits, ignoring class ID -1."""
    if raw.ndim == 0 or raw.shape[:-1] != targets.shape or not raw.numel():
        raise ValueError('CE expects nonempty logits [..., V] and targets [...]')
    vocab = raw.shape[-1]
    _validate_ce(targets, raw, vocab, cap, _validated_targets)
    out = _MaterializedCE.apply(raw.reshape(-1, vocab).contiguous(), _flatten_targets(targets), cap, scale)
    return out.reshape(targets.shape)


def linear_nll(x, weight, targets, *, cap=0., scale=1., cce=False, token_tile=512, vocab_tile=2048,
               _validated_targets=False):
    """Per-token exact NLL, with optional tiled projection instead of stored logits."""
    if (x.ndim == 0 or x.shape[:-1] != targets.shape or weight.ndim != 2
            or x.shape[-1] != weight.shape[1] or min(weight.shape) == 0 or targets.numel() == 0):
        raise ValueError('linear CE expects nonempty hidden [..., D], weight [V, D], targets [...]')
    if weight.device != x.device:
        raise ValueError('linear CE weights and hidden states must share a device')
    _validate_ce(targets, x, weight.shape[0], cap, _validated_targets)
    if not cce:
        return nll_from_logits(linear(x, weight), targets, cap=cap, scale=scale,
                               _validated_targets=True)
    if token_tile <= 0 or vocab_tile <= 0:
        raise ValueError('CE tile sizes must be positive')
    target = _flatten_targets(targets)
    h = x.reshape(-1, x.shape[-1])
    if h.is_cuda:
        out = _TiledCE.apply(h.to(torch.bfloat16), weight, target, cap, scale, token_tile, vocab_tile)
    else:
        out = _StreamingCE.apply(h, weight, target, cap, scale, token_tile, vocab_tile)
    return out.reshape(targets.shape)


def _ce_update(raw, targets, max_z, denom, picked, start, cap, scale, *, initial=False):
    """Merge one CPU projection tile's row statistics."""
    local_m, local_d, target, present = _ce_rows(raw, targets, start, cap, scale)
    if initial:
        max_z.copy_(local_m)
        denom.copy_(local_d)
        picked.copy_(torch.where(present, target, 0))
    else:
        maximum = torch.maximum(max_z, local_m)
        denom.mul_((max_z - maximum).exp()).addcmul_(local_d, (local_m - maximum).exp())
        max_z.copy_(maximum)
        picked.copy_(torch.where(present, target, picked))


def _ce_backward(raw, target, dy, max_z, denom, cap, scale):
    if raw.is_cuda:
        _, bwd = _training_jit()['ce']
        m, n = raw.shape
        out = torch.empty_like(raw)
        with torch.cuda.device(raw.device):
            bwd[(_ceil(raw.numel(), 256),)](raw, target, dy, max_z, denom, out, m*n,
                                           N=n, CAP=cap, SCALE=scale)
        return out
    return _ce_gradient(raw, target, dy, max_z, denom, 0, cap, scale)


def _ce_state(like):
    rows = like.shape[0]
    opts = dict(device=like.device, dtype=_work_dtype(like))
    return tuple(torch.empty(rows, **opts) for _ in range(3))


def _ce_result(max_z, denom, picked, targets):
    return torch.where(targets >= 0, (max_z - picked) + denom.log(), 0)


class _MaterializedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, target, cap, scale):
        max_z, denom, picked = _ce_state(raw)
        if raw.is_cuda:
            fwd, _ = _training_jit()['ce']
            m, n = raw.shape
            with torch.cuda.device(raw.device):
                fwd[(m,)](raw, target, max_z, denom, picked, N=n, CAP=cap, SCALE=scale,
                          BLOCK=_pow2(n), num_warps=16 if n > 8192 else 4)
        else:
            _ce_update(raw, target, max_z, denom, picked, 0, cap, scale, initial=True)
        ctx.save_for_backward(raw, target, max_z, denom)
        ctx.meta = cap, scale
        return _ce_result(max_z, denom, picked, target)

    @staticmethod
    def backward(ctx, dy):
        raw, target, max_z, denom = ctx.saved_tensors
        return _ce_backward(raw, target, dy.contiguous(), max_z, denom, *ctx.meta), None, None, None


class _StreamingCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, target, cap, scale, tm, tn):
        max_z, denom, picked = _ce_state(h)
        for n in range(0, w.shape[0], tn):
            w_tile = w[n:n + tn].to(h.dtype)
            for m in range(0, h.shape[0], tm):
                rows = slice(m, m + tm)
                raw = h[rows] @ w_tile.T
                _ce_update(raw, target[rows], max_z[rows], denom[rows], picked[rows], n, cap, scale, initial=n == 0)
        ctx.save_for_backward(h, w, target, max_z, denom)
        ctx.meta = cap, scale, tm, tn
        return _ce_result(max_z, denom, picked, target)

    @staticmethod
    def backward(ctx, dy):
        h, w, target, max_z, denom = ctx.saved_tensors
        cap, scale, tm, tn = ctx.meta
        dy = dy.contiguous()
        dh = torch.zeros(h.shape, device=h.device, dtype=_work_dtype(h)) if ctx.needs_input_grad[0] else None
        dw = torch.zeros(w.shape, device=w.device, dtype=_work_dtype(w)) if ctx.needs_input_grad[1] else None
        for n in range(0, w.shape[0], tn):
            cols = slice(n, n + tn)
            w_tile = w[cols].to(h.dtype)
            for m in range(0, h.shape[0], tm):
                rows = slice(m, m + tm)
                h_tile = h[rows]
                raw = h_tile @ w_tile.T
                dz = _ce_gradient(raw, target[rows], dy[rows], max_z[rows], denom[rows], n, cap, scale)
                dz = dz.to(_work_dtype(h))
                if dh is not None:
                    dh[rows].addmm_(dz, w_tile.to(dh.dtype))
                if dw is not None:
                    dw[cols].addmm_(dz.T.to(dw.dtype), h_tile.to(dw.dtype))
        return dh, dw, None, None, None, None, None


class _TiledCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, weight, target, cap, scale, tm, tn):
        project, merge, _ = _training_jit()['tiled_ce']
        w = weight.to(torch.bfloat16)
        m, d = h.shape
        n = w.shape[0]
        tiles = _ceil(n, 64)
        opts = dict(device=h.device, dtype=torch.float32)
        maxima, sums, picks = torch.empty((3, m, tiles), **opts).unbind()
        max_z, denom, nll = torch.empty((3, m), **opts).unbind()
        with torch.cuda.device(h.device):
            project[(tiles, _ceil(m, 32))](
                h, w, target, maxima, sums, picks, m, n, d, *h.stride(), *w.stride(), cap, scale)
            merge[(m,)](target, maxima, sums, picks, max_z, denom, nll, tiles, _pow2(tiles))
        ctx.save_for_backward(h, w, target, max_z, denom)
        ctx.meta = cap, scale, min(tm, m), min(tn, n)
        return nll

    @staticmethod
    def backward(ctx, dy):
        h, w, target, max_z, denom = ctx.saved_tensors
        cap, scale, tm, tn = ctx.meta
        m, d = h.shape
        n = w.shape[0]
        dh = torch.empty(h.shape, device=h.device, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        dw = torch.empty(w.shape, device=w.device, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        dy = dy.contiguous()
        # Reuse one bounded scratch tile containing only rounded dZ, never logits.
        scratch = torch.empty((tm, tn), device=h.device, dtype=torch.bfloat16)
        _, _, gradient = _training_jit()['tiled_ce']
        with torch.cuda.device(h.device):
            for j in range(0, n, tn):
                cols = slice(j, j + tn)
                w_tile = w[cols]
                for i in range(0, m, tm):
                    rows = slice(i, i + tm)
                    h_tile = h[rows]
                    mr, nr = h_tile.shape[0], w_tile.shape[0]
                    dz = scratch[:mr, :nr]
                    gradient[(_ceil(nr, 64), _ceil(mr, 32))](
                        h_tile, w_tile, target[rows], dy[rows], max_z[rows], denom[rows], dz,
                        mr, nr, d, *h_tile.stride(), *w_tile.stride(), tn, j, cap, scale)
                    if dh is not None:
                        _bf16_mm(dz, w_tile, dh[rows], add=j != 0)
                    if dw is not None:
                        _bf16_mm(dz.T, h_tile, dw[cols], add=i != 0)
        return dh, dw, None, None, None, None, None


def _ceil(n, d):
    return (n + d - 1) // d


def _pow2(n):
    return 1 << (n - 1).bit_length()


def _bf16_mm(a, b, c, *, add):
    m, k = a.shape
    n = b.shape[1]
    kernel = _training_jit()['mm']
    with torch.cuda.device(a.device):
        kernel[(_ceil(m, 32), _ceil(n, 64))](a, b, c, m, n, k, *a.stride(), *b.stride(), *c.stride(),
                                            add, num_warps=4, num_stages=3)


@lru_cache(maxsize=1)
def _training_jit():
    # Keep Triton and its CUDA dependencies out of CPU imports.
    global _train_tl, _train_libdevice
    import triton
    import triton.language as _train_tl
    from triton.language.extra.cuda import libdevice as _train_libdevice

    @triton.jit
    def rms_forward(X, W, Y, U, D: _train_tl.constexpr, HEADS: _train_tl.constexpr,
                    WEIGHT: _train_tl.constexpr, EPS: _train_tl.constexpr, BLOCK: _train_tl.constexpr):
        row = _train_tl.program_id(0)
        d = _train_tl.arange(0, BLOCK)
        x = _train_tl.load(X + row * D + d, d < D, 0).to(_train_tl.float32)
        u = _train_tl.rsqrt(_train_tl.sum(x * x, 0) / D + EPS)
        y = x * u
        if WEIGHT:
            y *= _train_tl.load(W + (row % HEADS) * D + d, d < D, 0)
        _train_tl.store(Y + row * D + d, y, d < D)
        _train_tl.store(U + row, u)

    @triton.jit
    def rms_backward(X, W, DY, U, DX, D: _train_tl.constexpr, HEADS: _train_tl.constexpr,
                     WEIGHT: _train_tl.constexpr, BLOCK: _train_tl.constexpr):
        row = _train_tl.program_id(0)
        d = _train_tl.arange(0, BLOCK)
        u = _train_tl.load(U + row)
        xn = _train_tl.load(X + row * D + d, d < D, 0).to(_train_tl.float32) * u
        v = _train_tl.load(DY + row * D + d, d < D, 0).to(_train_tl.float32)
        if WEIGHT:
            v *= _train_tl.load(W + (row % HEADS) * D + d, d < D, 0)
        dx = (v - xn * (_train_tl.sum(v * xn, 0) / D)) * u
        _train_tl.store(DX + row * D + d, dx, d < D)

    @triton.jit
    def rms_gain(X, DY, U, PARTIAL, D: _train_tl.constexpr, HEADS: _train_tl.constexpr,
                 GROUPS: _train_tl.constexpr):
        chunk, head, part = _train_tl.program_id(0), _train_tl.program_id(1), _train_tl.program_id(2)
        r = chunk * 32 + _train_tl.arange(0, 32)
        d = part * 64 + _train_tl.arange(0, 64)
        row = r * HEADS + head
        offset = row[:, None] * D + d[None, :]
        mask = (r[:, None] < GROUPS) & (d[None, :] < D)
        x = _train_tl.load(X + offset, mask, 0).to(_train_tl.float32)
        dy = _train_tl.load(DY + offset, mask, 0).to(_train_tl.float32)
        u = _train_tl.load(U + row, r < GROUPS, 0)
        dw = _train_tl.sum((x * u[:, None]) * dy, 0)
        _train_tl.store(PARTIAL + (chunk * HEADS + head) * D + d, dw, d < D)

    @triton.jit
    def rotate(X, COS, SIN, Y, COUNT, T: _train_tl.constexpr, H: _train_tl.constexpr,
               D: _train_tl.constexpr, INVERSE: _train_tl.constexpr):
        i = _train_tl.program_id(0) * 256 + _train_tl.arange(0, 256)
        angle = (i // (H * D) % T) * (D // 2) + (i % D) // 2
        c = _train_tl.load(COS + angle, i < COUNT, 0)
        s = _train_tl.load(SIN + angle, i < COUNT, 0)
        x = _train_tl.load(X + i, i < COUNT, 0).to(_train_tl.float32)
        pair = _train_tl.load(X + (i ^ 1), i < COUNT, 0).to(_train_tl.float32)
        sign = _train_tl.where(i % 2 == 0, -1., 1.)
        if INVERSE:
            sign = -sign
        _train_tl.store(Y + i, x * c + sign * pair * s, i < COUNT)

    @triton.jit
    def activation(X, V, DY, Y, DV, COUNT, KIND: _train_tl.constexpr, BACKWARD: _train_tl.constexpr):
        i = _train_tl.program_id(0) * 256 + _train_tl.arange(0, 256)
        valid = i < COUNT
        x = _train_tl.load(X + i, valid, 0).to(_train_tl.float32)
        if BACKWARD:
            dy = _train_tl.load(DY + i, valid, 0).to(_train_tl.float32)
        if KIND == 'swiglu':
            v = _train_tl.load(V + i, valid, 0).to(_train_tl.float32)
            s = _train_tl.sigmoid(x)
            a = x * s
            if BACKWARD:
                y = dy * v * (s + a * (1 - s))
                _train_tl.store(DV + i, dy * a, valid)
            else:
                y = a * v
        elif KIND == 'relu2':
            a = _train_tl.maximum(x, 0.)
            if BACKWARD:
                y = dy * 2 * a
            else:
                y = a * a
        else:
            cdf = 0.5 * (1 + _train_libdevice.erf(x * 0.7071067811865476))
            if BACKWARD:
                y = dy * (cdf + x * 0.3989422804014327 * _train_tl.exp(-0.5 * x * x))
            else:
                y = x * cdf
        _train_tl.store(Y + i, y, valid)

    @triton.jit
    def ce_update(Z, TARGET, MAX_Z, DENOM, PICKED, N: _train_tl.constexpr,
                  CAP: _train_tl.constexpr, SCALE: _train_tl.constexpr, BLOCK: _train_tl.constexpr):
        row = _train_tl.program_id(0)
        col = _train_tl.arange(0, BLOCK)
        z = _train_tl.load(Z + row * N + col, col < N, 0).to(_train_tl.float32) * SCALE
        target = _train_tl.load(TARGET + row)
        picked = _train_tl.load(Z + row * N + target, (target >= 0) & (target < N), 0).to(_train_tl.float32) * SCALE
        if CAP > 0:
            z = _train_libdevice.tanh(z / CAP) * CAP
            picked = _train_libdevice.tanh(picked / CAP) * CAP
        z = _train_tl.where(col < N, z, -float('inf'))
        maximum = _train_tl.max(z, 0)
        denom = _train_tl.sum(_train_tl.exp(z - maximum), 0)
        _train_tl.store(MAX_Z + row, maximum)
        _train_tl.store(DENOM + row, denom)
        _train_tl.store(PICKED + row, picked)

    @triton.jit
    def ce_gradient(Z, TARGET, DY, MAX_Z, DENOM, DZ, COUNT, N: _train_tl.constexpr,
                    CAP: _train_tl.constexpr, SCALE: _train_tl.constexpr):
        i = _train_tl.program_id(0) * 256 + _train_tl.arange(0, 256)
        valid = i < COUNT
        row, col = i // N, i % N
        target = _train_tl.load(TARGET + row, valid, -1)
        z = _train_tl.load(Z + i, valid, 0).to(_train_tl.float32) * SCALE
        if CAP > 0:
            tanh = _train_libdevice.tanh(z / CAP)
            z = tanh * CAP
        maximum = _train_tl.load(MAX_Z + row, valid, 0)
        denom = _train_tl.load(DENOM + row, valid, 1)
        dz = _train_tl.exp(z - maximum) / denom - (target == col).to(_train_tl.float32)
        if CAP > 0:
            dz *= 1 - tanh * tanh
        dy = _train_tl.load(DY + row, valid & (target >= 0), 0)
        _train_tl.store(DZ + i, _train_tl.where(target >= 0, dz * (dy * SCALE), 0.), valid)

    @triton.jit
    def tiled_logits(H, W, row, col, M: _train_tl.constexpr, N: _train_tl.constexpr, D: _train_tl.constexpr,
                     H0: _train_tl.constexpr, H1: _train_tl.constexpr, W0: _train_tl.constexpr, W1: _train_tl.constexpr):
        feat = _train_tl.arange(0, 32)
        acc = _train_tl.full((32, 64), 0., _train_tl.float32)
        for block in range(_train_tl.cdiv(D, 32)):
            k = block * 32 + feat
            x = _train_tl.load(H + row[:, None].to(_train_tl.int64) * H0 + k[None, :] * H1,
                               (row[:, None] < M) & (k[None, :] < D), 0)
            w = _train_tl.load(W + col[None, :].to(_train_tl.int64) * W0 + k[:, None] * W1,
                               (col[None, :] < N) & (k[:, None] < D), 0)
            acc = _train_tl.dot(x, w, acc)
        # Match the materialized projection's BF16 output rounding before the cap.
        return acc.to(_train_tl.bfloat16).to(_train_tl.float32)

    @triton.jit
    def tiled_ce_project(H, W, TARGET, MAXIMA, SUMS, PICKS,
                         M: _train_tl.constexpr, N: _train_tl.constexpr, D: _train_tl.constexpr,
                         H0: _train_tl.constexpr, H1: _train_tl.constexpr, W0: _train_tl.constexpr, W1: _train_tl.constexpr,
                         CAP: _train_tl.constexpr, SCALE: _train_tl.constexpr):
        tile = _train_tl.program_id(0)
        row = _train_tl.program_id(1) * 32 + _train_tl.arange(0, 32)
        col = tile * 64 + _train_tl.arange(0, 64)
        z = tiled_logits(H, W, row, col, M, N, D, H0, H1, W0, W1) * SCALE
        if CAP > 0:
            z = _train_libdevice.tanh(z / CAP) * CAP
        target = _train_tl.load(TARGET + row, row < M, -1)
        picked = _train_tl.sum(_train_tl.where(target[:, None] == col[None, :], z, 0.), 1)
        z = _train_tl.where(col[None, :] < N, z, -float('inf'))
        maximum = _train_tl.max(z, 1)
        denom = _train_tl.sum(_train_tl.exp(z - maximum[:, None]), 1)
        offset = row * _train_tl.cdiv(N, 64) + tile
        _train_tl.store(MAXIMA + offset, maximum, row < M)
        _train_tl.store(SUMS + offset, denom, row < M)
        _train_tl.store(PICKS + offset, picked, row < M)

    @triton.jit
    def tiled_ce_merge(TARGET, MAXIMA, SUMS, PICKS, MAX_Z, DENOM, NLL,
                       TILES: _train_tl.constexpr, BLOCK: _train_tl.constexpr):
        row = _train_tl.program_id(0)
        tile = _train_tl.arange(0, BLOCK)
        offset = row * TILES + tile
        maxima = _train_tl.load(MAXIMA + offset, tile < TILES, -float('inf'))
        sums = _train_tl.load(SUMS + offset, tile < TILES, 0.)
        picked = _train_tl.sum(_train_tl.load(PICKS + offset, tile < TILES, 0.), 0)
        maximum = _train_tl.max(maxima, 0)
        denom = _train_tl.sum(_train_tl.exp(maxima - maximum) * sums, 0)
        target = _train_tl.load(TARGET + row)
        _train_tl.store(MAX_Z + row, maximum)
        _train_tl.store(DENOM + row, denom)
        _train_tl.store(NLL + row, _train_tl.where(target >= 0, (maximum - picked) + _train_tl.log(denom), 0.))

    @triton.jit
    def tiled_ce_gradient(H, W, TARGET, DY, MAX_Z, DENOM, DZ,
                          M: _train_tl.constexpr, N: _train_tl.constexpr, D: _train_tl.constexpr,
                          H0: _train_tl.constexpr, H1: _train_tl.constexpr, W0: _train_tl.constexpr,
                          W1: _train_tl.constexpr, DZ0: _train_tl.constexpr, START,
                          CAP: _train_tl.constexpr, SCALE: _train_tl.constexpr):
        row = _train_tl.program_id(1) * 32 + _train_tl.arange(0, 32)
        col = _train_tl.program_id(0) * 64 + _train_tl.arange(0, 64)
        z = tiled_logits(H, W, row, col, M, N, D, H0, H1, W0, W1) * SCALE
        if CAP > 0:
            tanh = _train_libdevice.tanh(z / CAP)
            z = tanh * CAP
        target = _train_tl.load(TARGET + row, row < M, -1)
        maximum = _train_tl.load(MAX_Z + row, row < M, 0.)
        denom = _train_tl.load(DENOM + row, row < M, 1.)
        dz = (_train_tl.exp(z - maximum[:, None]) / denom[:, None]
              - (target[:, None] == col[None, :] + START).to(_train_tl.float32))
        if CAP > 0:
            dz *= 1 - tanh * tanh
        live = target >= 0
        dy = _train_tl.load(DY + row, (row < M) & live, 0.)
        grad = _train_tl.where(live[:, None], dz * (dy[:, None] * SCALE), 0.)
        _train_tl.store(DZ + row[:, None] * DZ0 + col[None, :], grad, (row[:, None] < M) & (col[None, :] < N))

    @triton.jit
    def bf16_mm(A, B, C, M: _train_tl.constexpr, N: _train_tl.constexpr, K: _train_tl.constexpr,
                A0: _train_tl.constexpr, A1: _train_tl.constexpr, B0: _train_tl.constexpr, B1: _train_tl.constexpr,
                C0: _train_tl.constexpr, C1: _train_tl.constexpr, ADD: _train_tl.constexpr):
        r = _train_tl.program_id(0) * 32 + _train_tl.arange(0, 32)
        c = _train_tl.program_id(1) * 64 + _train_tl.arange(0, 64)
        k = _train_tl.arange(0, 32)
        acc = _train_tl.full((32, 64), 0, _train_tl.float32)
        for block in range(_train_tl.cdiv(K, 32)):
            p = block * 32 + k
            a = _train_tl.load(A + r[:, None] * A0 + p[None, :] * A1,
                               (r[:, None] < M) & (p[None, :] < K), 0)
            b = _train_tl.load(B + p[:, None] * B0 + c[None, :] * B1,
                               (p[:, None] < K) & (c[None, :] < N), 0)
            acc = _train_tl.dot(a, b, acc)
        ptr = C + r[:, None] * C0 + c[None, :] * C1
        mask = (r[:, None] < M) & (c[None, :] < N)
        if ADD:
            acc += _train_tl.load(ptr, mask, 0)
        _train_tl.store(ptr, acc, mask)

    return dict(rms=(rms_forward, rms_backward, rms_gain), rope=rotate, activation=activation,
                ce=(ce_update, ce_gradient), tiled_ce=(tiled_ce_project, tiled_ce_merge, tiled_ce_gradient), mm=bf16_mm)


def training_sm80_specs():
    """Yield (JIT function, signature, constants, options) for offline Triton 3.1 compilation."""
    yield from grouped_int8_sm80_specs()
    jit = _training_jit()
    fwd, bwd, gain = jit['rms']
    for d, heads, dtype in ((1600, 1, '*fp32'), (2560, 1, '*fp32'), (80, 32, '*bf16')):
        rms = dict(D=d, HEADS=heads, WEIGHT=True, BLOCK=_pow2(d))
        yield fwd, dict(X=dtype, W='*fp32', Y=dtype, U='*fp32'), dict(rms, EPS=1e-5), {}
        yield bwd, dict(X=dtype, W='*fp32', DY=dtype, U='*fp32', DX=dtype), rms, {}
        yield gain, dict(X=dtype, DY=dtype, U='*fp32', PARTIAL='*fp32'), dict(D=d, HEADS=heads, GROUPS=4096), {}
    rms = dict(D=80, HEADS=1, WEIGHT=False, BLOCK=128)
    yield fwd, dict(X='*bf16', W='*bf16', Y='*bf16', U='*fp32'), dict(rms, EPS=1e-5), {}
    yield bwd, dict(X='*bf16', W='*bf16', DY='*bf16', U='*fp32', DX='*bf16'), rms, {}
    for d, h in ((64, 25), (80, 32)):
        for inverse in (False, True):
            yield jit['rope'], dict(X='*bf16', COS='*fp32', SIN='*fp32', Y='*bf16', COUNT='i32'), dict(
                T=4096, H=h, D=d, INVERSE=inverse), {}
    for kind in ('swiglu', 'relu2', 'gelu'):
        for backward in (False, True):
            yield jit['activation'], dict(X='*bf16', V='*bf16', DY='*bf16', Y='*bf16', DV='*bf16', COUNT='i32'), dict(
                KIND=kind, BACKWARD=backward), {}
    fwd, bwd = jit['ce']
    for n, cap, scale, dtype in ((32000, 0., 1., '*bf16'), (32000, 30., .5, '*bf16'), (32000, 30., 1., '*fp32')):
        meta = dict(N=n, CAP=cap, SCALE=scale)
        yield fwd, dict(Z=dtype, TARGET='*i64', MAX_Z='*fp32', DENOM='*fp32', PICKED='*fp32'), dict(
            meta, BLOCK=_pow2(n)), dict(num_warps=16 if n > 8192 else 4)
        yield bwd, dict(Z=dtype, TARGET='*i64', DY='*fp32', MAX_Z='*fp32', DENOM='*fp32', DZ=dtype, COUNT='i32'), meta, {}
    project, merge, gradient = jit['tiled_ce']
    activations = dict(H='*bf16', W='*bf16', TARGET='*i64')
    partials = dict(MAXIMA='*fp32', SUMS='*fp32', PICKS='*fp32')
    stats = dict(MAX_Z='*fp32', DENOM='*fp32')
    for m, n, d, cap, scale in ((8192, 32000, 1600, 30., 1.), (137, 4097, 33, 0., .5)):
        tiles = _ceil(n, 64)
        yield project, dict(activations, **partials), dict(
            M=m, N=n, D=d, H0=d, H1=1, W0=d, W1=1, CAP=cap, SCALE=scale), {}
        yield merge, dict(TARGET='*i64', **partials, **stats, NLL='*fp32'), dict(TILES=tiles, BLOCK=_pow2(tiles)), {}
    for m, n, d, cap, scale in ((512, 2048, 1600, 30., 1.), (43, 1, 33, 0., .5)):
        yield gradient, dict(activations, DY='*fp32', **stats, DZ='*bf16', START='i32'), dict(
            M=m, N=n, D=d, H0=d, H1=1, W0=d, W1=1, DZ0=2048, CAP=cap, SCALE=scale), {}
    for m, n, k, a_s, b_s, add in (
        (6400, 1600, 4096, (1, 6400), (1600, 1), False),
        (512, 1600, 2048, (2048, 1), (1600, 1), True),
        (1283, 1600, 511, (1, 1283), (1600, 1), True),
    ):
        yield jit['mm'], dict(A='*bf16', B='*bf16', C='*fp32'), dict(
            M=m, N=n, K=k, A0=a_s[0], A1=a_s[1], B0=b_s[0], B1=b_s[1], C0=n, C1=1, ADD=add
        ), dict(num_warps=4, num_stages=3)
