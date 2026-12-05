"""Projection, normalization, RoPE, SwiGLU and exact next-token NLL."""

from functools import lru_cache

import torch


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
            _bf16_mm(dy.reshape(-1, w.shape[0]).T, x.reshape(-1, w.shape[1]), dw)
        return dx, dw


def rms_norm(x, weight, eps=1e-5):
    """Normalize the last axis with an FP32 gain."""
    if x.is_cuda:
        return _RMS.apply(x.contiguous(), weight.contiguous(), eps)
    xf = x.to(_work_dtype(x))
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (y * weight).to(x.dtype)


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        fwd, _, _ = _training_jit()['rms']
        d = x.shape[-1]
        rows = x.numel() // d
        heads = weight.shape[0] if weight.ndim == 2 else 1
        out = torch.empty_like(x)
        rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
        with torch.cuda.device(x.device):
            fwd[(rows,)](x, weight, out, rstd,
                         D=d, HEADS=heads, EPS=eps, BLOCK=_pow2(d))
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
                bwd[(rows,)](x, weight, dy, rstd, dx,
                             D=d, HEADS=heads, BLOCK=_pow2(d))
            if ctx.needs_input_grad[1]:
                groups = rows // heads
                partial = torch.empty((_ceil(groups, 32), heads, d), dtype=torch.float32, device=x.device)
                gain[(_ceil(groups, 32), heads, _ceil(d, 64))](x, dy, rstd, partial,
                                                              D=d, HEADS=heads, GROUPS=groups)
                dw = partial.sum(0).reshape_as(weight)
        return dx, dw, None


def rope(x, cos, sin):
    """Rotate interleaved pairs in [B,T,H,D], using [T,D/2] trig tables."""
    if x.is_cuda:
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
    if gate.is_cuda:
        return _SwiGLU.apply(gate.contiguous(), value.contiguous())
    x, v = gate.to(_work_dtype(gate)), value.to(_work_dtype(value))
    return (x * x.sigmoid() * v).to(gate.dtype)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, value):
        ctx.save_for_backward(x, value)
        out = torch.empty_like(x)
        kernel = _training_jit()['activation']
        with torch.cuda.device(x.device):
            kernel[(_ceil(x.numel(), 256),)](x, value, x, out, out, x.numel(), BACKWARD=False)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, value = ctx.saved_tensors
        dx, dv = torch.empty_like(x), torch.empty_like(value)
        kernel = _training_jit()['activation']
        with torch.cuda.device(x.device):
            kernel[(_ceil(x.numel(), 256),)](x, value, dy.contiguous(), dx, dv, x.numel(), BACKWARD=True)
        return dx, dv


def linear_nll(x, weight, targets):
    """Per-token NLL from the materialized BF16 readout (FP32 on CPU)."""
    raw = linear(x, weight).reshape(-1, weight.shape[0]).contiguous()
    target = targets.reshape(-1).to(torch.int64).contiguous()
    return _MaterializedCE.apply(raw, target).reshape(targets.shape)


class _MaterializedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, target):
        m, n = raw.shape
        if raw.is_cuda:
            max_z, denom, picked = (torch.empty(m, device=raw.device, dtype=torch.float32) for _ in range(3))
            fwd, _ = _training_jit()['ce']
            with torch.cuda.device(raw.device):
                fwd[(m,)](raw, target, max_z, denom, picked, N=n,
                          BLOCK=_pow2(n), num_warps=16 if n > 8192 else 4)
        else:
            z = raw.to(_work_dtype(raw))
            max_z = z.amax(-1)
            denom = (z - max_z[:, None]).exp().sum(-1)
            picked = z.gather(1, target.clamp_min(0)[:, None]).squeeze(1)
        ctx.save_for_backward(raw, target, max_z, denom)
        return torch.where(target >= 0, (max_z - picked) + denom.log(), 0)

    @staticmethod
    def backward(ctx, dy):
        raw, target, max_z, denom = ctx.saved_tensors
        dy = dy.contiguous()
        m, n = raw.shape
        if raw.is_cuda:
            _, bwd = _training_jit()['ce']
            out = torch.empty_like(raw)
            with torch.cuda.device(raw.device):
                bwd[(_ceil(raw.numel(), 256),)](raw, target, dy, max_z, denom, out, m*n, N=n)
        else:
            z = raw.to(_work_dtype(raw))
            p = (z - max_z[:, None]).exp() / denom[:, None]
            p = p - (target[:, None] == torch.arange(n, device=z.device)).to(p.dtype)
            out = torch.where(target[:, None] >= 0, p * dy[:, None], 0).to(raw.dtype)
        return out, None


def _ceil(n, d):
    return (n + d - 1) // d


def _pow2(n):
    return 1 << (n - 1).bit_length()


def _bf16_mm(a, b, c):
    m, k = a.shape
    n = b.shape[1]
    kernel = _training_jit()['mm']
    with torch.cuda.device(a.device):
        kernel[(_ceil(m, 32), _ceil(n, 64))](a, b, c, m, n, k, *a.stride(), *b.stride(), *c.stride(),
                                            num_warps=4, num_stages=3)


@lru_cache(maxsize=1)
def _training_jit():
    # Keep Triton and its CUDA dependencies out of CPU imports.
    global _train_tl
    import triton
    import triton.language as _train_tl

    @triton.jit
    def rms_forward(X, W, Y, U, D: _train_tl.constexpr, HEADS: _train_tl.constexpr,
                    EPS: _train_tl.constexpr, BLOCK: _train_tl.constexpr):
        row = _train_tl.program_id(0)
        d = _train_tl.arange(0, BLOCK)
        x = _train_tl.load(X + row * D + d, d < D, 0).to(_train_tl.float32)
        u = _train_tl.rsqrt(_train_tl.sum(x * x, 0) / D + EPS)
        y = x * u
        y *= _train_tl.load(W + (row % HEADS) * D + d, d < D, 0)
        _train_tl.store(Y + row * D + d, y, d < D)
        _train_tl.store(U + row, u)

    @triton.jit
    def rms_backward(X, W, DY, U, DX, D: _train_tl.constexpr, HEADS: _train_tl.constexpr,
                     BLOCK: _train_tl.constexpr):
        row = _train_tl.program_id(0)
        d = _train_tl.arange(0, BLOCK)
        u = _train_tl.load(U + row)
        xn = _train_tl.load(X + row * D + d, d < D, 0).to(_train_tl.float32) * u
        v = _train_tl.load(DY + row * D + d, d < D, 0).to(_train_tl.float32)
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
    def activation(X, V, DY, Y, DV, COUNT, BACKWARD: _train_tl.constexpr):
        i = _train_tl.program_id(0) * 256 + _train_tl.arange(0, 256)
        valid = i < COUNT
        x = _train_tl.load(X + i, valid, 0).to(_train_tl.float32)
        if BACKWARD:
            dy = _train_tl.load(DY + i, valid, 0).to(_train_tl.float32)
        v = _train_tl.load(V + i, valid, 0).to(_train_tl.float32)
        s = _train_tl.sigmoid(x)
        a = x * s
        if BACKWARD:
            y = dy * v * (s + a * (1 - s))
            _train_tl.store(DV + i, dy * a, valid)
        else:
            y = a * v
        _train_tl.store(Y + i, y, valid)

    @triton.jit
    def ce_update(Z, TARGET, MAX_Z, DENOM, PICKED, N: _train_tl.constexpr,
                  BLOCK: _train_tl.constexpr):
        row = _train_tl.program_id(0)
        col = _train_tl.arange(0, BLOCK)
        z = _train_tl.load(Z + row * N + col, col < N, 0).to(_train_tl.float32)
        target = _train_tl.load(TARGET + row)
        picked = _train_tl.load(Z + row * N + target, (target >= 0) & (target < N), 0).to(_train_tl.float32)
        z = _train_tl.where(col < N, z, -float('inf'))
        maximum = _train_tl.max(z, 0)
        denom = _train_tl.sum(_train_tl.exp(z - maximum), 0)
        _train_tl.store(MAX_Z + row, maximum)
        _train_tl.store(DENOM + row, denom)
        _train_tl.store(PICKED + row, picked)

    @triton.jit
    def ce_gradient(Z, TARGET, DY, MAX_Z, DENOM, DZ, COUNT, N: _train_tl.constexpr):
        i = _train_tl.program_id(0) * 256 + _train_tl.arange(0, 256)
        valid = i < COUNT
        row, col = i // N, i % N
        target = _train_tl.load(TARGET + row, valid, -1)
        z = _train_tl.load(Z + i, valid, 0).to(_train_tl.float32)
        maximum = _train_tl.load(MAX_Z + row, valid, 0)
        denom = _train_tl.load(DENOM + row, valid, 1)
        dz = _train_tl.exp(z - maximum) / denom - (target == col).to(_train_tl.float32)
        dy = _train_tl.load(DY + row, valid & (target >= 0), 0)
        _train_tl.store(DZ + i, _train_tl.where(target >= 0, dz * dy, 0.), valid)

    @triton.jit
    def bf16_mm(A, B, C, M: _train_tl.constexpr, N: _train_tl.constexpr, K: _train_tl.constexpr,
                A0: _train_tl.constexpr, A1: _train_tl.constexpr, B0: _train_tl.constexpr, B1: _train_tl.constexpr,
                C0: _train_tl.constexpr, C1: _train_tl.constexpr):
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
        _train_tl.store(ptr, acc, mask)

    return dict(rms=(rms_forward, rms_backward, rms_gain), rope=rotate, activation=activation,
                ce=(ce_update, ce_gradient), mm=bf16_mm)
