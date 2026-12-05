"""Per-head selective state space and DeltaNet replacement attention branches."""

from functools import lru_cache

import torch

from ..segments import continuous_segments
from ..train.ops import causal_conv, linear


_SSM_CHUNK = 64
_SSM_CHANNELS = 4
_DELTA_CHUNK = 32
_STATES = 16


def _work(x):
    dtype = torch.float64 if not x.is_cuda and x.dtype == torch.float64 else torch.float32
    return x.to(dtype)


def _zero_adjoint(grad, value):
    return grad * torch.where(grad == 0, 0., value)


class _ScanMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return x * y

    @staticmethod
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        return (_zero_adjoint(grad, y).sum_to_size(x.shape),
                _zero_adjoint(grad, x).sum_to_size(y.shape))


class _ZOH(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, dt):
        z = dt * a
        small = z.abs() < 0.05
        series = dt * (1 + z * (0.5 + z * (1/6 + z * (1/24 + z / 120))))
        decay = z.exp()
        integral = torch.where(small, series, torch.expm1(z) / torch.where(small, 1., a))
        ctx.save_for_backward(a, dt, decay, integral)
        return decay, integral

    @staticmethod
    def backward(ctx, ddecay, dintegral):
        a, dt, decay, integral = ctx.saved_tensors
        z = dt * a
        small = z.abs() < 0.05
        di_da = torch.where(small, dt.square() * (0.5 + z * (1/3 + z * (1/8 + z / 30))),
                            (dt * decay - integral) / torch.where(small, 1., a))
        di_dt = torch.where(small, 1 + z * (1 + z * (0.5 + z * (1/6 + z / 24))), decay)
        de = _zero_adjoint(ddecay, decay)
        return ((_zero_adjoint(de, dt) + _zero_adjoint(dintegral, di_da)).sum_to_size(a.shape),
                (_zero_adjoint(de, a) + _zero_adjoint(dintegral, di_dt)).sum_to_size(dt.shape))


class _EmptyScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shape, reads, *inputs):
        ctx.save_for_backward(reads, *inputs)
        return reads, reads.new_zeros(shape)

    @staticmethod
    def backward(ctx, *unused):
        grads = (torch.zeros_like(x) if needed else None
                 for x, needed in zip(ctx.saved_tensors, ctx.needs_input_grad[1:], strict=True))
        return (None, *grads)


def selective_scan(x, b, c, dt, a, docs=None, *, presegmented=False):
    """Diagonal ZOH scan. x/dt: [B,T,H,D], b/c: [B,T,H,N], a: [H,D,N].

    A contiguous run carries state; a document change starts a new run.
    Set presegmented for already assigned run IDs. Returns per-token reads
    [B,T,H,D] and final state [B,H,D,N].
    """
    x, b, c, dt, a = map(_work, (x, b, c, dt, a))
    shape = (x.shape[0], *a.shape)
    if not x.shape[1]:
        return _EmptyScan.apply(shape, x, b, c, dt, a)
    docs = docs if presegmented else continuous_segments(docs)
    if x.is_cuda:
        return _SelectiveCUDA.apply(*(t.contiguous() for t in (x, b, c, dt, a)),
                                    None if docs is None else docs.contiguous())
    state = None
    mul = _ScanMul.apply
    reads = []
    for t in range(x.shape[1]):
        decay, integral = _ZOH.apply(a, dt[:, t, :, :, None])
        write = mul(mul(integral, x[:, t, :, :, None]), b[:, t, :, None, :])
        if state is not None:
            if docs is not None:
                keep = (docs[:, t] == docs[:, t-1])[:, None, None, None]
                decay = torch.where(keep, decay, 1.)
                state = torch.where(keep, state, 0.)
            write = mul(decay, state) + write
        state = write
        reads.append(mul(state, c[:, t, :, None, :]).sum(dim=-1))
    return torch.stack(reads, dim=1), state


class _SelectiveCUDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, b, c, dt, a, docs):
        batch, seq, heads, width = x.shape
        n = a.shape[-1]
        chunks = (seq + _SSM_CHUNK - 1) // _SSM_CHUNK
        y = torch.empty_like(x)
        last = x.new_empty((batch, heads, width, n))
        tape = any(ctx.needs_input_grad[:5])
        entry = x.new_empty((chunks, *last.shape)) if tape else last
        grid = ((width + _SSM_CHANNELS - 1) // _SSM_CHANNELS, heads, batch)
        with torch.cuda.device(x.device):
            _recurrent_jit()[0][grid](x, b, c, dt, a, docs if docs is not None else x, y, last, entry,
                                      BATCH=batch, T=seq, H=heads, D=width, N=n,
                                      NS=_pow2(n), C=_SSM_CHUNK, CH=_SSM_CHANNELS,
                                      DOCS=docs is not None, TAPE=tape)
        ctx.save_for_backward(x, b, c, dt, a, docs, entry)
        return y, last

    @staticmethod
    def backward(ctx, dy, dlast):
        x, b, c, dt, a, docs, entry = ctx.saved_tensors
        batch, seq, heads, width = x.shape
        n = a.shape[-1]
        dx = torch.empty_like(x)
        ddt = torch.empty_like(dt)
        groups = (width + _SSM_CHANNELS - 1) // _SSM_CHANNELS
        # Distinct CTAs merge their B/C contributions in a fixed order.
        dbc = b.new_empty((2, groups, *b.shape))
        da = torch.empty_like(dlast, memory_format=torch.contiguous_format)
        with torch.cuda.device(x.device):
            _recurrent_jit()[1][(groups, heads, batch)](
                x, b, c, dt, a, docs if docs is not None else x, entry, dy.contiguous(), dlast.contiguous(),
                dx, ddt, dbc, da, BATCH=batch, T=seq, H=heads, D=width, N=n,
                NS=_pow2(n), C=_SSM_CHUNK, CH=_SSM_CHANNELS, DOCS=docs is not None)
        db, dc = dbc.sum(dim=1).unbind(0)
        return dx, db, dc, ddt, da.sum(dim=0), None


def _pow2(value):
    return 1 << (value - 1).bit_length()


def _unit_solve(lower, rhs, docs, heads, *, transpose=False):
    """Solve (I + L)X = R or (I + L)^T X = R for a strictly lower L."""
    n, d = rhs.shape[-2:]
    if rhs.is_cuda:
        rhs = rhs.contiguous()
        sol = torch.empty_like(rhs)
        with torch.cuda.device(rhs.device):
            _recurrent_jit()[2][(rhs.shape[0], (d + 15) // 16)](
                lower, rhs, sol, rhs if docs is None else docs, N=n, D=d, ROWS=_pow2(n), COLS=16,
                TRANSPOSE=transpose, SEGMENTED=docs is not None,
                DOC_STRIDE=0 if docs is None else docs.stride(0), DOC_STEP=0 if docs is None else docs.stride(1),
                HEADS=heads)
        return sol
    sol = rhs.clone()
    doc_rows = None if docs is None else docs.repeat_interleave(heads, dim=0)
    indices = range(n-1, 0, -1) if transpose else range(n-1)
    for i in indices:
        rows = slice(0, i) if transpose else slice(i+1, n)
        coeff = (lower[:, i, rows] if transpose else lower[:, rows, i]).unsqueeze(-1)
        pivot = sol[:, i:i+1]
        if doc_rows is not None:
            same = (doc_rows[:, rows] == doc_rows[:, i:i+1]).unsqueeze(-1)
            pivot = torch.where(same, pivot, 0.)
            if transpose:
                coeff = torch.where(pivot != 0, coeff, 0.)
        sol[:, rows].addcmul_(coeff, pivot, value=-1)
    return sol


def _delta_masks(t, lo, hi, seg):
    ij = t[lo:hi]
    triangle = ij[:, None] >= ij
    if seg is None:
        return triangle, ij[:, None] > ij, None, None, None
    local = seg[:, lo:hi]
    same = (local[:, :, None] == local[:, None, :]).unsqueeze(1)
    keep = (local == seg[:, lo-1:lo]) if lo else torch.zeros_like(local, dtype=torch.bool)
    end = (local == local[:, -1:])[:, None, :, None]
    return triangle & same, (ij[:, None] > ij) & same, keep[:, None, :, None], end, local


def _select(x, mask):
    return x if mask is None else torch.where(mask, x, 0.)


def _delta_mm(a, b, mask=None, *, contract=False, adjoint=0):
    """Include only selected output pairs or row/contract pairs in a dot."""
    if mask is None:
        return a @ b
    if mask.ndim == 2:
        return (a @ b).masked_fill(~mask, 0.)  # Unsegmented causal output mask.
    if a.is_cuda:
        batch, heads, rows, inner = a.shape
        columns = b.shape[-1]
        out = a.new_empty((batch, heads, rows, columns))
        ms = tuple(0 if size == 1 else stride for size, stride in zip(mask.shape, mask.stride(), strict=True))
        with torch.cuda.device(a.device):
            _recurrent_jit()[3][(batch * heads * rows * ((columns + 7) // 8),)](
                a, b, mask, out, HEADS=heads, M=rows, K=inner, N=columns,
                SA=a.stride(), SB=b.stride(), SM=(ms[0], ms[2], ms[3]),
                BK=min(_pow2(inner), 64), BN=8, CONTRACT=contract, ADJOINT=adjoint)
        return out
    live = mask.unsqueeze(-1 if contract else -2)
    left = torch.where(live, a.unsqueeze(-1), 0.)
    right = torch.where(live, b.unsqueeze(-3), 0.)
    if adjoint == 1:
        right = torch.where(left != 0, right, 0.)
    elif adjoint == 2:
        left = torch.where(right != 0, left, 0.)
    return (left * right).sum(dim=-2)


def _delta_tiles(q, k, v, beta, state, tri, strict, keep, end, docs, *, backward=False):
    kt = k.transpose(-2, -1)
    gram = _delta_mm(k, kt, strict)
    lower = (beta * gram).masked_fill(~strict, 0.)
    innovation = v - _delta_mm(k, state, keep)
    u = _unit_solve(lower.flatten(0, 1), (beta * innovation).flatten(0, 1), docs, q.shape[1]).reshape_as(v)
    read = _delta_mm(q, kt, tri)
    if backward:
        return u, read, lower, gram, innovation
    y = _delta_mm(q, state, keep) + _delta_mm(read, u, tri if docs is not None else None, contract=True)
    state1 = _select(state, None if keep is None else keep[..., -1:, :])
    state1 = state1 + _delta_mm(kt, u, None if end is None else end.transpose(-2, -1), contract=True)
    return y, state1


class _Delta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, beta, seg):
        batch, heads, seq, key = q.shape
        state = q.new_zeros((batch, heads, key, v.shape[-1]))
        y = torch.empty_like(v)
        tape = q.new_empty(((seq + _DELTA_CHUNK - 1) // _DELTA_CHUNK, *state.shape)) if any(ctx.needs_input_grad[:4]) else None
        ix = torch.arange(seq, device=q.device)
        for i, lo in enumerate(range(0, seq, _DELTA_CHUNK)):
            hi = min(lo + _DELTA_CHUNK, seq)
            if tape is not None:
                tape[i].copy_(state)
            sl = slice(lo, hi)
            y[:, :, sl], state = _delta_tiles(q[:, :, sl], k[:, :, sl], v[:, :, sl], beta[:, :, sl], state,
                                             *_delta_masks(ix, lo, hi, seg))
        ctx.save_for_backward(q, k, v, beta, seg, tape)
        return y, state

    @staticmethod
    def backward(ctx, dy, carry):
        q, k, v, beta, seg, tape = ctx.saved_tensors
        seq = q.shape[2]
        ix = torch.arange(seq, device=q.device)
        dq, dk, dv, dbeta = (torch.empty_like(t) for t in (q, k, v, beta))
        for i in range(len(tape)-1, -1, -1):
            lo, hi = i * _DELTA_CHUNK, min((i+1) * _DELTA_CHUNK, seq)
            sl = slice(lo, hi)
            qi, ki, vi, bi, gi = (t[:, :, sl] for t in (q, k, v, beta, dy))
            state = tape[i]
            tri, strict, keep, end, docs = _delta_masks(ix, lo, hi, seg)
            u, read, lower, gram, innovation = _delta_tiles(qi, ki, vi, bi, state, tri, strict, keep, end,
                                                            docs, backward=True)
            tr = lambda x: None if x is None else x.transpose(-2, -1)
            segmented = docs is not None
            du = (_delta_mm(tr(read), gi, tr(tri) if segmented else None, contract=True, adjoint=2) +
                  _delta_mm(ki, carry, end, adjoint=2))
            dr = _unit_solve(lower.flatten(0, 1), du.flatten(0, 1), docs, q.shape[1], transpose=True).reshape_as(du)
            dl = -_delta_mm(dr, tr(u), strict, adjoint=1)
            dg = _zero_adjoint(dl, bi)
            d_read = _delta_mm(gi, tr(u), tri, adjoint=1)
            dvi = _zero_adjoint(dr, bi)
            dq[:, :, sl] = (_delta_mm(gi, tr(state), keep, adjoint=1) +
                            _delta_mm(d_read, ki, tri if segmented else None, contract=True, adjoint=1))
            dk[:, :, sl] = (_delta_mm(-dvi, tr(state), keep, adjoint=1) +
                            _delta_mm(tr(d_read), qi, tr(tri) if segmented else None, contract=True, adjoint=1) +
                            _delta_mm(dg + tr(dg), ki, (strict | tr(strict)) if segmented else None,
                                      contract=True, adjoint=1) +
                            _delta_mm(u, tr(carry), end, adjoint=2))
            dv[:, :, sl] = dvi
            dbeta[:, :, sl] = (_zero_adjoint(dr, innovation).sum(-1, keepdim=True) +
                               _zero_adjoint(dl, gram).sum(-1, keepdim=True))
            carry = (_select(carry, None if keep is None else keep[..., -1:, :]) +
                     _delta_mm(tr(qi), gi, tr(keep), contract=True, adjoint=2) +
                     _delta_mm(tr(ki), -dvi, tr(keep), contract=True, adjoint=2))
        return dq, dk, dv, dbeta, None


def delta_scan(q, k, v, beta, docs=None, *, presegmented=False):
    """Delta write-then-read, inputs [B,T,H,D], beta [B,T,H].

    Returns reads [B,T,H,Dv] and final state [B,H,Dk,Dv] with keys as rows.
    Query and key are already normalized by the caller. Set presegmented
    when docs contain already assigned contiguous run IDs.
    """
    q, k, v, beta = map(_work, (q, k, v, beta))
    if not q.shape[1]:
        batch, _, heads, keys = q.shape
        return _EmptyScan.apply((batch, heads, keys, v.shape[-1]), v, q, k, beta)
    q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
    beta = beta.transpose(1, 2).unsqueeze(-1).contiguous()
    seg = docs if presegmented else continuous_segments(docs)
    y, last = _Delta.apply(q, k, v, beta, seg)
    return y.transpose(1, 2), last


def _silu(x):
    return x * x.sigmoid()


def _unit(x):
    return x * x.square().sum(-1, keepdim=True).clamp_min(1e-24).rsqrt()


class RecurrentBlock:
    """Bias-free projections around an FP32 recurrence; owns no unregistered weights."""
    def __init__(self, m, prefix, variant):
        d, self.heads = m.preset.width, m.preset.heads
        self.width = d // self.heads
        self.variant = variant
        if variant == 'selective_ssm':
            self.input = m._matrix(f'{prefix}.ssm_in', d, d)
            self.gate = m._matrix(f'{prefix}.ssm_gate', d, d)
            self.conv = m._matrix(f'{prefix}.ssm_conv', 4, d, role='convolution', std=0.25)
            self.b = m._matrix(f'{prefix}.ssm_b', d, self.heads * _STATES)
            self.c = m._matrix(f'{prefix}.ssm_c', d, self.heads * _STATES)
            self.dt = m._matrix(f'{prefix}.ssm_dt', d, d)
            log_a = torch.arange(1, _STATES+1, dtype=torch.float32, device=m.device).log()
            log_a = log_a.expand(self.heads, self.width, _STATES).clone()
            self.log_a = m._parameter(f'{prefix}.ssm_log_a', log_a, 'gate', self.width, _STATES)
            dt_bias = torch.full((self.heads, self.width), -3., dtype=torch.float32, device=m.device)
            self.dt_bias = m._parameter(f'{prefix}.ssm_dt_bias', dt_bias, 'gate', self.width, self.width)
        elif variant == 'deltanet':
            self.q = m._matrix(f'{prefix}.delta_q', d, d)
            self.k = m._matrix(f'{prefix}.delta_k', d, d)
            self.v = m._matrix(f'{prefix}.delta_v', d, d)
            self.beta = m._matrix(f'{prefix}.delta_beta', d, self.heads, role='gate')
        else:
            raise ValueError(f'Unknown recurrence: {variant!r}')
        self.out = m._matrix(f'{prefix}.recurrent_out', d, d, residual=True)

    def __call__(self, x, docs=None, *, presegmented=False):
        docs = docs if presegmented else continuous_segments(docs)
        batch, seq, _ = x.shape
        shape = (batch, seq, self.heads, self.width)
        if self.variant == 'selective_ssm':
            u = _silu(causal_conv(_work(linear(x, self.input)), self.conv.T, docs, presegmented=True))
            b, c = (_work(linear(u, w)).reshape(batch, seq, self.heads, _STATES) for w in (self.b, self.c))
            dt = _work(linear(u, self.dt)).reshape(shape) + self.dt_bias
            dt = torch.logaddexp(dt, dt.new_zeros(()))
            y, _ = selective_scan(u.reshape(shape), b, c, dt, -self.log_a.exp(), docs, presegmented=True)
            y = y.flatten(2) * _silu(_work(linear(x, self.gate)))
        else:
            q, k = (_unit(_silu(_work(linear(x, w)).reshape(shape))) for w in (self.q, self.k))
            v = _work(linear(x, self.v)).reshape(shape)
            beta = _work(linear(x, self.beta)).sigmoid()
            y, _ = delta_scan(q, k, v, beta, docs, presegmented=True)
            y = y.flatten(2)
        return linear(y, self.out)


@lru_cache(maxsize=1)
def _recurrent_jit():
    import triton
    global _rt, _rlib, _affine_join, _adjoint_join, _affine_value, _adjoint_mul
    global _zoh_terms, _load_ssm_terms, _ssm_same_doc
    import triton.language as _rt
    from triton.language.extra.cuda import libdevice as _rlib

    @triton.jit
    def _affine_value(a, b, reset, carry):
        return _rt.where(reset, 1., a) * _rt.where(reset, 0., carry) + b

    @triton.jit
    def _adjoint_mul(grad, value):
        return grad * _rt.where(grad == 0., 0., value)

    @triton.jit
    def _affine_join(la, lv, lr, ra, rv, rr):
        return (_rt.where(rr, 1., ra) * _rt.where(rr, 1., la),
                _affine_value(ra, rv, rr, lv), lr | rr)

    @triton.jit
    def _adjoint_join(la, lv, lr, ra, rv, rr):
        return (_rt.where(rr, 1., ra) * _rt.where(rr, 1., la),
                _adjoint_mul(_rt.where(rr, 0., lv), ra) + rv, lr | rr)

    @triton.jit
    def _zoh_terms(a, dt):
        z = a * dt
        decay = _rt.exp(z)
        small = _rt.abs(z) < 0.05
        safe = _rt.where(small, 1., a)
        integral = _rt.where(small, dt * (1 + z * (0.5 + z * (1./6 + z * (1./24 + z / 120)))),
                             _rlib.expm1(z) / safe)
        return decay, integral

    @triton.jit
    def _load_ssm_terms(X, B, DT, DOC, b, h, t, d, s, valid, a,
                        T: _rt.constexpr, H: _rt.constexpr, D: _rt.constexpr, N: _rt.constexpr,
                        DOCS: _rt.constexpr):
        base = (b * T + t) * H + h
        xd = base[:, None] * D + d[None, :]
        bp = base[:, None] * N + s[None, :]
        x = _rt.load(X + xd, valid[:, None] & (d[None, :] < D), 0.)
        dt = _rt.load(DT + xd, valid[:, None] & (d[None, :] < D), 0.)
        mix = _rt.load(B + bp, valid[:, None] & (s[None, :] < N), 0.)
        keep = _ssm_same_doc(DOC, b, t, valid, T, DOCS)
        decay, integral = _zoh_terms(a[None, :, :], dt[:, :, None])
        reset = _rt.broadcast_to(~keep[:, None, None], decay.shape)
        return decay, integral * x[:, :, None] * mix[:, None, :], reset, integral, dt, x, mix

    @triton.jit
    def _ssm_same_doc(DOC, b, t, valid, T: _rt.constexpr, DOCS: _rt.constexpr):
        if DOCS:
            current = _rt.load(DOC + b*T + t, valid, 0)
            previous = _rt.load(DOC + b*T + t-1, valid & (t > 0), 0)
            return (~valid) | ((t > 0) & (current == previous))
        return _rt.full(t.shape, True, _rt.int1)

    @triton.jit
    def selective_fwd(X, B, R, DT, A, DOC, Y, LAST, ENTRY,
                      BATCH: _rt.constexpr, T: _rt.constexpr, H: _rt.constexpr, D: _rt.constexpr,
                      N: _rt.constexpr, NS: _rt.constexpr, C: _rt.constexpr, CH: _rt.constexpr,
                      DOCS: _rt.constexpr, TAPE: _rt.constexpr):
        batch, head = _rt.program_id(2), _rt.program_id(1)
        d = _rt.program_id(0) * CH + _rt.arange(0, CH)
        n = _rt.arange(0, NS)
        r = _rt.arange(0, C)
        aidx = (head * D + d[:, None]) * N + n[None, :]
        mask = (d[:, None] < D) & (n[None, :] < N)
        sidx = batch * H*D*N + aidx
        a = _rt.load(A + aidx, mask, 0.)
        state = _rt.full((CH, NS), 0., _rt.float32)
        for chunk in range(_rt.cdiv(T, C)):
            if TAPE:
                _rt.store(ENTRY + chunk * BATCH*H*D*N + sidx, state, mask)
            t = chunk*C + r
            ca, cb, reset, _, _, _, _ = _load_ssm_terms(X, B, DT, DOC, batch, head, t, d, n, t < T, a, T, H, D, N, DOCS)
            pa, pb, pr = _rt.associative_scan((ca, cb, reset), 0, _affine_join)
            values = _affine_value(pa, pb, pr, state[None, :, :])
            at = ((batch*T + t) * H + head)
            read = _rt.load(R + at[:, None]*N + n[None, :], (t[:, None] < T) & (n[None, :] < N), 0.)
            y = _rt.sum(values * read[:, None, :], 2)
            _rt.store(Y + at[:, None]*D + d[None, :], y, (t[:, None] < T) & (d[None, :] < D))
            state = _rt.sum(_rt.where(r[:, None, None] == C-1, values, 0.), 0)
        _rt.store(LAST + sidx, state, mask)

    @triton.jit
    def selective_bwd(X, B, R, DT, A, DOC, ENTRY, DY, DLAST, DX, DDT, DBC, DA,
                      BATCH: _rt.constexpr, T: _rt.constexpr, H: _rt.constexpr, D: _rt.constexpr,
                      N: _rt.constexpr, NS: _rt.constexpr, C: _rt.constexpr, CH: _rt.constexpr,
                      DOCS: _rt.constexpr):
        group, head, batch = _rt.program_id(0), _rt.program_id(1), _rt.program_id(2)
        d = group * CH + _rt.arange(0, CH)
        n = _rt.arange(0, NS)
        r = _rt.arange(0, C)
        aidx = (head * D + d[:, None]) * N + n[None, :]
        smask = (d[:, None] < D) & (n[None, :] < N)
        sidx = batch * H*D*N + aidx
        a = _rt.load(A + aidx, smask, 0.)
        carry = _rt.load(DLAST + sidx, smask, 0.)
        ga = _rt.full((CH, NS), 0., _rt.float32)
        for rev in range(_rt.cdiv(T, C)):
            chunk = _rt.cdiv(T, C) - 1 - rev
            start = _rt.load(ENTRY + chunk * BATCH*H*D*N + sidx, smask, 0.)
            t = chunk*C + r
            # Exclusive scan of the chunk: each row needs the state before its own write.
            pa, pb, pr, _, _, _, _ = _load_ssm_terms(X, B, DT, DOC, batch, head, t-1, d, n,
                                                      (r > 0) & (t-1 < T), a, T, H, D, N, DOCS)
            fa, fb, fr = _rt.associative_scan((pa, pb, pr), 0, _affine_join)
            prev = _affine_value(fa, fb, fr, start[None, :, :])
            decay, cb, reset, integral, dt, x, mix = _load_ssm_terms(
                X, B, DT, DOC, batch, head, t, d, n, t < T, a, T, H, D, N, DOCS)
            state = _affine_value(decay, cb, reset, prev)
            at = (batch*T + t) * H + head
            atn = at[:, None]*N + n[None, :]
            atd = at[:, None]*D + d[None, :]
            md = (t[:, None] < T) & (d[None, :] < D)
            mn = (t[:, None] < T) & (n[None, :] < N)
            read = _rt.load(R + atn, mn, 0.)
            dy = _rt.load(DY + atd, md, 0.)
            # The incoming adjoint flows through padded identities at the end of a tail chunk.
            next_valid = (r < C-1) & (t+1 < T)
            next_dt = _rt.load(DT + atd + H*D, next_valid[:, None] & (d[None, :] < D), 0.)
            next_keep = _ssm_same_doc(DOC, batch, t+1, next_valid, T, DOCS)
            next_a = _rt.exp(next_dt[:, :, None] * a[None, :, :])
            next_reset = _rt.broadcast_to(~next_keep[:, None, None], next_a.shape)
            adj = _adjoint_mul(dy[:, :, None], read[:, None, :]) + _rt.where(r[:, None, None] == C-1, carry[None, :, :], 0.)
            _, gh, _ = _rt.associative_scan((next_a, adj, next_reset), 0, _adjoint_join, reverse=True)
            gc_prev = _adjoint_mul(_rt.where(reset, 0., gh), decay)
            carry = _rt.sum(_rt.where(r[:, None, None] == 0, gc_prev, 0.), 0)
            gp = _adjoint_mul(gc_prev, prev)
            gb = _adjoint_mul(_adjoint_mul(gh, mix[:, None, :]), x[:, :, None])
            z = dt[:, :, None] * a[None, :, :]
            small = _rt.abs(z) < 0.05
            di_da = _rt.where(small, dt[:, :, None] * dt[:, :, None] * (0.5 + z * (1./3 + z * (1./8 + z / 30))),
                              (dt[:, :, None] * decay - integral) / _rt.where(small, 1., a[None, :, :]))
            valid = (t[:, None, None] < T) & smask[None, :, :]
            ga += _rt.sum(_rt.where(valid, _adjoint_mul(gp, dt[:, :, None]) + _adjoint_mul(gb, di_da), 0.), 0)
            g_integral = _adjoint_mul(gh, integral)
            gx = _rt.sum(_rt.where(valid, _adjoint_mul(g_integral, mix[:, None, :]), 0.), 2)
            gdt = _rt.sum(_rt.where(valid, _adjoint_mul(gp, a[None, :, :]) + _adjoint_mul(gb, decay), 0.), 2)
            gbasis = _rt.sum(_adjoint_mul(gh, integral * x[:, :, None]), 1)
            gc = _rt.sum(_adjoint_mul(dy[:, :, None], state), 1)
            stride: _rt.constexpr = BATCH*T*H*N
            _rt.store(DX + atd, gx, md)
            _rt.store(DDT + atd, gdt, md)
            _rt.store(DBC + group*stride + atn, gbasis, mn)
            _rt.store(DBC + (_rt.cdiv(D, CH)+group)*stride + atn, gc, mn)
        _rt.store(DA + sidx, ga, smask)

    @triton.jit
    def delta_solve(L, RHS, SOL, DOC, N: _rt.constexpr, D: _rt.constexpr, ROWS: _rt.constexpr,
                    COLS: _rt.constexpr, TRANSPOSE: _rt.constexpr, SEGMENTED: _rt.constexpr,
                    DOC_STRIDE: _rt.constexpr, DOC_STEP: _rt.constexpr, HEADS: _rt.constexpr):
        g = _rt.program_id(0)
        i = _rt.arange(0, ROWS)
        j = _rt.program_id(1) * COLS + _rt.arange(0, COLS)
        ri = N-1-i if TRANSPOSE else i
        addr = (g*N + ri[:, None])*D + j[None, :]
        mask = (i[:, None] < N) & (j[None, :] < D)
        sol = _rt.load(RHS + addr, mask, 0.)
        if SEGMENTED:
            row_docs = _rt.load(DOC + (g // HEADS) * DOC_STRIDE + ri * DOC_STEP, i < N, 0)
        for col in range(N-1):
            # In reverse row order L^T is again lower triangular.
            off = (g*N + N-1-col)*N + ri if TRANSPOSE else (g*N + ri)*N + col
            active = (col < i) & (i < N)
            if SEGMENTED:
                pivot_doc = _rt.load(DOC + (g // HEADS) * DOC_STRIDE + (N-1-col if TRANSPOSE else col) * DOC_STEP)
                active &= row_docs == pivot_doc
            coeff = _rt.load(L + off, active, 0.)
            pivot = _rt.sum(_rt.where(i[:, None] == col, sol, 0.), 0)
            term = _rt.where(active[:, None], pivot[None, :], 0.)
            sol -= _adjoint_mul(term, coeff[:, None]) if TRANSPOSE else coeff[:, None] * term
        _rt.store(SOL + addr, sol, mask)

    @triton.jit
    def delta_mm(A, B, MASK, OUT, HEADS: _rt.constexpr, M: _rt.constexpr, K: _rt.constexpr, N: _rt.constexpr,
                 SA: _rt.constexpr, SB: _rt.constexpr, SM: _rt.constexpr, BK: _rt.constexpr, BN: _rt.constexpr,
                 CONTRACT: _rt.constexpr, ADJOINT: _rt.constexpr):
        p = _rt.program_id(0)
        tiles: _rt.constexpr = (N + BN - 1) // BN
        j = p % tiles * BN + _rt.arange(0, BN)
        i = p // tiles % M
        group = p // (tiles * M)
        batch, head = group // HEADS, group % HEADS
        acc = _rt.full((BK, BN), 0., _rt.float32)
        for start in range(_rt.cdiv(K, BK)):
            k = start * BK + _rt.arange(0, BK)
            if CONTRACT:
                live = _rt.load(MASK + batch * SM[0] + i * SM[1] + k * SM[2], k < K, False)
                valid = live[:, None] & (j[None, :] < N)
            else:
                live = _rt.load(MASK + batch * SM[0] + i * SM[1] + j * SM[2], j < N, False)
                valid = live[None, :] & (k[:, None] < K)
            # Select both operands before multiplication, including the carried state.
            lhs = _rt.load(A + batch * SA[0] + head * SA[1] + i * SA[2] + k * SA[3], k < K, 0.)
            lhs = _rt.where(valid, lhs[:, None], 0.)
            rhs = _rt.load(B + batch * SB[0] + head * SB[1] + k[:, None] * SB[2] + j[None, :] * SB[3], valid, 0.)
            if ADJOINT == 1:
                acc += _adjoint_mul(lhs, rhs)
            elif ADJOINT == 2:
                acc += _adjoint_mul(rhs, lhs)
            else:
                acc += lhs * rhs
        _rt.store(OUT + (group * M + i) * N + j, _rt.sum(acc, 0), j < N)

    return selective_fwd, selective_bwd, delta_solve, delta_mm


def recurrent_sm80_specs():
    """Offline SM80 compile coverage for training and partial chunks."""
    fwd, bwd, solve, mm = _recurrent_jit()
    fp32 = '*fp32'
    for seq, heads, width, docs, tape in ((4096, 16, 64, False, True), (4096, 32, 80, True, True),
                                           (69, 2, 7, True, True), (69, 2, 7, True, False),
                                           (9, 16, 2, True, True)):
        base = dict(X=fp32, B=fp32, R=fp32, DT=fp32, A=fp32, DOC='*i32' if docs else fp32)
        meta = dict(BATCH=2, T=seq, H=heads, D=width, N=_STATES, NS=_STATES,
                    C=_SSM_CHUNK, CH=_SSM_CHANNELS, DOCS=docs)
        yield fwd, dict(base, Y=fp32, LAST=fp32, ENTRY=fp32), dict(meta, TAPE=tape), {}
        if tape:
            yield bwd, dict(base, ENTRY=fp32, DY=fp32, DLAST=fp32, DX=fp32, DDT=fp32, DBC=fp32, DA=fp32), meta, {}
    for n, d in ((32, 64), (32, 80), (5, 7), (1, 7), (9, 2)):
        for trans in (False, True):
            segmented = d != 80
            yield solve, dict(L=fp32, RHS=fp32, SOL=fp32, DOC='*i32' if segmented else fp32), dict(
                N=n, D=d, ROWS=_pow2(n), COLS=16, TRANSPOSE=trans, SEGMENTED=segmented,
                DOC_STRIDE=69 if segmented else 0, DOC_STEP=1 if segmented else 0, HEADS=16), {}
    for columns, contract, adjoint in ((7, False, 0), (17, True, 0), (64, True, 1), (7, False, 2)):
        yield mm, dict(A=fp32, B=fp32, MASK='*i1', OUT=fp32), dict(
            HEADS=2, M=32, K=32, N=columns, SA=(4096, 2048, 32, 1), SB=(2048, 1024, columns, 1),
            SM=(1024, 32, 1), BK=32, BN=8, CONTRACT=contract, ADJOINT=adjoint), {}
