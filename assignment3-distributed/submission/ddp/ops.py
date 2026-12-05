import torch
import triton
import triton.language as tl


def _ceil_div(n, d):
    return (n + d - 1) // d


def _next_pow2(n):
    return 1 << (n - 1).bit_length()


@triton.jit
def rms_forward_kernel(X, W, Y, U, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * D + cols, cols < D, 0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    tl.store(Y + row * D + cols, x * rstd * tl.load(W + cols, cols < D, 0), cols < D)
    tl.store(U + row, rstd)


@triton.jit
def rms_backward_kernel(X, W, DY, U, DX, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    rstd = tl.load(U + row)
    xn = tl.load(X + row * D + cols, cols < D, 0).to(tl.float32) * rstd
    weighted = tl.load(DY + row * D + cols, cols < D, 0).to(tl.float32) * tl.load(W + cols, cols < D, 0)
    tl.store(DX + row * D + cols, (weighted - xn * (tl.sum(weighted * xn, 0) / D)) * rstd, cols < D)


@triton.jit
def rms_gain_kernel(X, DY, U, PARTIAL, D: tl.constexpr, ROWS: tl.constexpr):
    chunk, part = tl.program_id(0), tl.program_id(1)
    rows = chunk * 32 + tl.arange(0, 32)
    cols = part * 64 + tl.arange(0, 64)
    offset = rows[:, None] * D + cols[None, :]
    mask = (rows[:, None] < ROWS) & (cols[None, :] < D)
    x = tl.load(X + offset, mask, 0).to(tl.float32)
    dy = tl.load(DY + offset, mask, 0).to(tl.float32)
    rstd = tl.load(U + rows, rows < ROWS, 0)
    tl.store(PARTIAL + chunk * D + cols, tl.sum((x * rstd[:, None]) * dy, 0), cols < D)


@triton.jit
def rope_kernel(X, COS, SIN, Y, COUNT, T: tl.constexpr, H: tl.constexpr,
                D: tl.constexpr, INVERSE: tl.constexpr):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    valid = idx < COUNT
    angle = (idx // (H * D) % T) * (D // 2) + (idx % D) // 2
    cos = tl.load(COS + angle, valid, 0)
    sin = tl.load(SIN + angle, valid, 0)
    x = tl.load(X + idx, valid, 0).to(tl.float32)
    pair = tl.load(X + (idx ^ 1), valid, 0).to(tl.float32)
    sign = tl.where(idx % 2 == 0, -1.0, 1.0)
    if INVERSE:
        sign = -sign
    tl.store(Y + idx, x * cos + sign * pair * sin, valid)


@triton.jit
def swiglu_kernel(X, V, DY, Y, DV, COUNT, BACKWARD: tl.constexpr):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    valid = idx < COUNT
    x = tl.load(X + idx, valid, 0).to(tl.float32)
    v = tl.load(V + idx, valid, 0).to(tl.float32)
    sig = tl.sigmoid(x)
    act = x * sig
    if BACKWARD:
        dy = tl.load(DY + idx, valid, 0).to(tl.float32)
        tl.store(DV + idx, dy * act, valid)
        tl.store(Y + idx, dy * v * (sig + act * (1 - sig)), valid)
    else:
        tl.store(Y + idx, act * v, valid)


@triton.jit
def ce_forward_kernel(Z, TARGET, MAX_Z, DENOM, PICKED, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    logits = tl.load(Z + row * N + col, col < N, 0).to(tl.float32)
    target = tl.load(TARGET + row)
    picked = tl.load(Z + row * N + target, (target >= 0) & (target < N), 0).to(tl.float32)
    logits = tl.where(col < N, logits, -float('inf'))
    max_val = tl.max(logits, 0)
    tl.store(MAX_Z + row, max_val)
    tl.store(DENOM + row, tl.sum(tl.exp(logits - max_val), 0))
    tl.store(PICKED + row, picked)


@triton.jit
def ce_backward_kernel(Z, TARGET, DY, MAX_Z, DENOM, DZ, COUNT, N: tl.constexpr):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    valid = idx < COUNT
    row, col = idx // N, idx % N
    target = tl.load(TARGET + row, valid, -1)
    logits = tl.load(Z + idx, valid, 0).to(tl.float32)
    max_val = tl.load(MAX_Z + row, valid, 0)
    denom = tl.load(DENOM + row, valid, 1)
    dz = tl.exp(logits - max_val) / denom - (target == col).to(tl.float32)
    dy = tl.load(DY + row, valid & (target >= 0), 0)
    tl.store(DZ + idx, tl.where(target >= 0, dz * dy, 0.0), valid)


@triton.jit
def bf16_mm_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                   A0: tl.constexpr, A1: tl.constexpr, B0: tl.constexpr, B1: tl.constexpr,
                   C0: tl.constexpr, C1: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    k_idx = tl.arange(0, 32)
    acc = tl.full((32, 64), 0, tl.float32)
    for block in range(tl.cdiv(K, 32)):
        k = block * 32 + k_idx
        a = tl.load(A + rows[:, None] * A0 + k[None, :] * A1, (rows[:, None] < M) & (k[None, :] < K), 0)
        b = tl.load(B + k[:, None] * B0 + cols[None, :] * B1, (k[:, None] < K) & (cols[None, :] < N), 0)
        acc = tl.dot(a, b, acc)
    tl.store(C + rows[:, None] * C0 + cols[None, :] * C1, acc, (rows[:, None] < M) & (cols[None, :] < N))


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
            lhs = dy.reshape(-1, w.shape[0]).T
            rhs = x.reshape(-1, w.shape[1])
            dw = torch.empty(w.shape, device=w.device, dtype=torch.float32)
            bf16_mm_kernel[(_ceil_div(lhs.shape[0], 32), _ceil_div(rhs.shape[1], 64))](
                lhs, rhs, dw, lhs.shape[0], rhs.shape[1], lhs.shape[1],
                *lhs.stride(), *rhs.stride(), *dw.stride(), num_warps=4, num_stages=3,
            )
        return dx, dw


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        d = x.shape[-1]
        rows = x.numel() // d
        out = torch.empty_like(x)
        rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
        rms_forward_kernel[(rows,)](x, weight, out, rstd, D=d, EPS=eps, BLOCK=_next_pow2(d))
        ctx.save_for_backward(x, weight, rstd)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        dy = dy.contiguous()
        d = x.shape[-1]
        rows = x.numel() // d
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x)
            rms_backward_kernel[(rows,)](x, weight, dy, rstd, dx, D=d, BLOCK=_next_pow2(d))
        if ctx.needs_input_grad[1]:
            chunks = _ceil_div(rows, 32)
            partial = torch.empty((chunks, d), dtype=torch.float32, device=x.device)
            rms_gain_kernel[(chunks, _ceil_div(d, 64))](x, dy, rstd, partial, D=d, ROWS=rows)
            dw = partial.sum(0)
        return dx, dw, None


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        _, t, h, d = x.shape
        out = torch.empty_like(x)
        rope_kernel[(_ceil_div(x.numel(), 256),)](x, cos, sin, out, x.numel(), T=t, H=h, D=d, INVERSE=False)
        return out

    @staticmethod
    def backward(ctx, dy):
        cos, sin = ctx.saved_tensors
        dy = dy.contiguous()
        _, t, h, d = dy.shape
        out = torch.empty_like(dy)
        rope_kernel[(_ceil_div(dy.numel(), 256),)](dy, cos, sin, out, dy.numel(), T=t, H=h, D=d, INVERSE=True)
        return out, None, None


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, value):
        ctx.save_for_backward(x, value)
        out = torch.empty_like(x)
        swiglu_kernel[(_ceil_div(x.numel(), 256),)](x, value, x, out, out, x.numel(), BACKWARD=False)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, value = ctx.saved_tensors
        dx, dv = torch.empty_like(x), torch.empty_like(value)
        swiglu_kernel[(_ceil_div(x.numel(), 256),)](x, value, dy.contiguous(), dx, dv, x.numel(), BACKWARD=True)
        return dx, dv


class _CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, target):
        rows, vocab = logits.shape
        max_z = torch.empty(rows, device=logits.device, dtype=torch.float32)
        denom = torch.empty(rows, device=logits.device, dtype=torch.float32)
        picked = torch.empty(rows, device=logits.device, dtype=torch.float32)
        ce_forward_kernel[(rows,)](logits, target, max_z, denom, picked, N=vocab,
                                   BLOCK=_next_pow2(vocab), num_warps=16 if vocab > 8192 else 4)
        ctx.save_for_backward(logits, target, max_z, denom)
        return torch.where(target >= 0, (max_z - picked) + denom.log(), 0)

    @staticmethod
    def backward(ctx, dy):
        logits, target, max_z, denom = ctx.saved_tensors
        grad = torch.empty_like(logits)
        ce_backward_kernel[(_ceil_div(logits.numel(), 256),)](
            logits, target, dy.contiguous(), max_z, denom, grad, logits.numel(), N=logits.shape[1],
        )
        return grad, None


def linear(x, weight):
    return _BF16Linear.apply(x.to(torch.bfloat16), weight)


def rms_norm(x, weight, eps=1e-5):
    return _RMSNorm.apply(x.contiguous(), weight.contiguous(), eps)


def rope(x, cos, sin):
    return _RoPE.apply(x.contiguous(), cos.contiguous(), sin.contiguous())


def swiglu(gate, value):
    return _SwiGLU.apply(gate.contiguous(), value.contiguous())


def linear_nll(x, weight, targets):
    logits = linear(x, weight).reshape(-1, weight.shape[0]).contiguous()
    target = targets.reshape(-1).to(torch.int64).contiguous()
    return _CrossEntropy.apply(logits, target).reshape(targets.shape)
