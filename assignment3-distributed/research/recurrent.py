"""Per-head selective state space and DeltaNet replacement attention branches."""

from functools import lru_cache

import torch

from ..train.ops import causal_conv, linear


_SSM_CHUNK = 64
_SSM_CHANNELS = 4
_DELTA_CHUNK = 32
_STATES = 16


def _segments(docs):
    # Segment numbers advance on every boundary, even if a label is reused later.
    changes = (docs[:, 1:] != docs[:, :-1]).cumsum(dim=1, dtype=torch.int32)
    return torch.cat((torch.zeros_like(docs[:, :1], dtype=torch.int32), changes), dim=1)


def _work(x):
    dtype = torch.float64 if not x.is_cuda and x.dtype == torch.float64 else torch.float32
    return x.to(dtype)


def _zoh(a, dt):
    z = dt * a
    small = z.abs() < 0.05
    series = dt * (1 + z * (0.5 + z * (1/6 + z * (1/24 + z / 120))))
    integral = torch.expm1(z) / torch.where(small, 1., a)
    return z.exp(), torch.where(small, series, integral)


def selective_scan(x, b, c, dt, a, docs=None):
    """Diagonal ZOH scan. x/dt: [B,T,H,D], b/c: [B,T,H,N], a: [H,D,N].

    A document change zeros the carry before the new token's write. Returns
    the per-token reads [B,T,H,D] and final state [B,H,D,N].
    """
    x, b, c, dt, a = map(_work, (x, b, c, dt, a))
    if x.is_cuda:
        return _SelectiveCUDA.apply(*(t.contiguous() for t in (x, b, c, dt, a)),
                                    None if docs is None else docs.contiguous())
    state = x.new_zeros((x.shape[0], *a.shape))
    reads = []
    for t in range(x.shape[1]):
        if docs is not None and t:
            state = state * (docs[:, t] == docs[:, t-1])[:, None, None, None]
        decay, integral = _zoh(a, dt[:, t, :, :, None])
        state = decay * state + integral * x[:, t, :, :, None] * b[:, t, :, None, :]
        reads.append((state * c[:, t, :, None, :]).sum(dim=-1))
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


def _unit_solve(lower, rhs, *, transpose=False):
    """Solve (I + L)X = R or (I + L)^T X = R for a strictly lower L."""
    n, d = rhs.shape[-2:]
    if rhs.is_cuda:
        rhs = rhs.contiguous()
        sol = torch.empty_like(rhs)
        with torch.cuda.device(rhs.device):
            _recurrent_jit()[2][(rhs.shape[0], (d + 15) // 16)](
                lower, rhs, sol, N=n, D=d, ROWS=_pow2(n), COLS=16, TRANSPOSE=transpose)
        return sol
    sol = rhs.clone()
    if transpose:
        for i in range(n-1, 0, -1):
            sol[:, :i].addcmul_(lower[:, i, :i, None], sol[:, i:i+1], value=-1)
    else:
        for i in range(n-1):
            sol[:, i+1:].addcmul_(lower[:, i+1:, i, None], sol[:, i:i+1], value=-1)
    return sol


def _delta_masks(t, lo, hi, seg):
    ij = t[lo:hi]
    triangle = ij[:, None] >= ij
    if seg is None:
        return triangle, ij[:, None] > ij, None, None
    local = seg[:, lo:hi]
    same = (local[:, :, None] == local[:, None, :]).unsqueeze(1)
    keep = (local == seg[:, max(lo-1, 0):max(lo-1, 0)+1])[:, None, :, None]
    end = (local == local[:, -1:])[:, None, :, None]
    return triangle & same, (ij[:, None] > ij) & same, keep, end


def _apply_mask(x, mask):
    return x if mask is None else x * mask


def _delta_tiles(q, k, v, beta, state, tri, strict, keep, end, *, backward=False):
    kt = k.transpose(-2, -1)
    gram = k @ kt
    lower = (beta * gram) * strict
    innovation = v - _apply_mask(k @ state, keep)
    u = _unit_solve(lower.flatten(0, 1), (beta * innovation).flatten(0, 1)).reshape_as(v)
    read = (q @ kt) * tri
    if backward:
        return u, read, lower, gram, innovation
    y = _apply_mask(q @ state, keep) + read @ u
    state1 = _apply_mask(state, None if keep is None else keep[..., -1:, :]) + _apply_mask(k, end).transpose(-2, -1) @ u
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
            tri, strict, keep, end = _delta_masks(ix, lo, hi, seg)
            u, read, lower, gram, innovation = _delta_tiles(qi, ki, vi, bi, state, tri, strict, keep, end, backward=True)
            tr = lambda x: x.transpose(-2, -1)
            du = tr(read) @ gi + _apply_mask(ki, end) @ carry
            dr = _unit_solve(lower.flatten(0, 1), du.flatten(0, 1), transpose=True).reshape_as(du)
            dl = -(dr @ tr(u)) * strict
            dg = dl * bi
            d_read = (gi @ tr(u)) * tri
            dvi = dr * bi
            d_p = -_apply_mask(dvi, keep)
            d_initial_read = _apply_mask(gi, keep)
            dq[:, :, sl] = d_initial_read @ tr(state) + d_read @ ki
            dk[:, :, sl] = d_p @ tr(state) + tr(d_read) @ qi + (dg + tr(dg)) @ ki + _apply_mask(u @ tr(carry), end)
            dv[:, :, sl] = dvi
            dbeta[:, :, sl] = (dr * innovation).sum(-1, keepdim=True) + (dl * gram).sum(-1, keepdim=True)
            carry = (_apply_mask(carry, None if keep is None else keep[..., -1:, :]) +
                     tr(qi) @ d_initial_read + tr(ki) @ d_p)
        return dq, dk, dv, dbeta, None


def delta_scan(q, k, v, beta, docs=None):
    """Delta write-then-read, inputs [B,T,H,D], beta [B,T,H].

    Returns reads [B,T,H,Dv] and final state [B,H,Dk,Dv] with keys as rows.
    Query and key are already normalized by the caller.
    """
    q, k, v = (_work(t).transpose(1, 2).contiguous() for t in (q, k, v))
    beta = _work(beta).transpose(1, 2).unsqueeze(-1).contiguous()
    seg = None if docs is None else _segments(docs)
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

    def __call__(self, x, docs):
        batch, seq, _ = x.shape
        shape = (batch, seq, self.heads, self.width)
        if self.variant == 'selective_ssm':
            seg = None if docs is None else _segments(docs)
            u = _silu(causal_conv(_work(linear(x, self.input)), self.conv.T, seg))
            b, c = (_work(linear(u, w)).reshape(batch, seq, self.heads, _STATES) for w in (self.b, self.c))
            dt = _work(linear(u, self.dt)).reshape(shape) + self.dt_bias
            dt = torch.logaddexp(dt, dt.new_zeros(()))
            y, _ = selective_scan(u.reshape(shape), b, c, dt, -self.log_a.exp(), docs)
            y = y.flatten(2) * _silu(_work(linear(x, self.gate)))
        else:
            q, k = (_unit(_silu(_work(linear(x, w)).reshape(shape))) for w in (self.q, self.k))
            v = _work(linear(x, self.v)).reshape(shape)
            beta = _work(linear(x, self.beta)).sigmoid()
            y, _ = delta_scan(q, k, v, beta, docs)
            y = y.flatten(2)
        return linear(y, self.out)


@lru_cache(maxsize=1)
def _recurrent_jit():
    import triton
    global _rt, _rlib, _affine_join, _zoh_terms, _load_ssm_terms, _ssm_same_doc
    import triton.language as _rt
    from triton.language.extra.cuda import libdevice as _rlib

    @triton.jit
    def _affine_join(la, lv, ra, rv):
        return ra * la, ra * lv + rv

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
        carry = _rt.where(keep[:, None, None], decay, 0.)
        return carry, integral * x[:, :, None] * mix[:, None, :], decay, integral, dt, x, mix, keep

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
            ca, cb, _, _, _, _, _, _ = _load_ssm_terms(X, B, DT, DOC, batch, head, t, d, n, t < T, a, T, H, D, N, DOCS)
            pa, pb = _rt.associative_scan((ca, cb), 0, _affine_join)
            values = pa * state[None, :, :] + pb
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
            pa, pb, _, _, _, _, _, _ = _load_ssm_terms(X, B, DT, DOC, batch, head, t-1, d, n,
                                                       (r > 0) & (t-1 < T), a, T, H, D, N, DOCS)
            fa, fb = _rt.associative_scan((pa, pb), 0, _affine_join)
            prev = fa * start[None, :, :] + fb
            ca, cb, decay, integral, dt, x, mix, keep = _load_ssm_terms(X, B, DT, DOC, batch, head, t, d, n,
                                                                       t < T, a, T, H, D, N, DOCS)
            state = ca * prev + cb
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
            next_a = _rt.where(next_keep[:, None, None], _rt.exp(next_dt[:, :, None] * a[None, :, :]), 0.)
            adj = dy[:, :, None] * read[:, None, :] + _rt.where(r[:, None, None] == C-1, carry[None, :, :], 0.)
            _, gh = _rt.associative_scan((next_a, adj), 0, _affine_join, reverse=True)
            carry = _rt.sum(_rt.where(r[:, None, None] == 0, ca * gh, 0.), 0)
            gp = _rt.where(keep[:, None, None], gh * decay * prev, 0.)
            gb = gh * x[:, :, None] * mix[:, None, :]
            z = dt[:, :, None] * a[None, :, :]
            small = _rt.abs(z) < 0.05
            di_da = _rt.where(small, dt[:, :, None] * dt[:, :, None] * (0.5 + z * (1./3 + z * (1./8 + z / 30))),
                              (dt[:, :, None] * decay - integral) / _rt.where(small, 1., a[None, :, :]))
            valid = (t[:, None, None] < T) & smask[None, :, :]
            ga += _rt.sum(_rt.where(valid, gp * dt[:, :, None] + gb * di_da, 0.), 0)
            gx = _rt.sum(_rt.where(valid, gh * integral * mix[:, None, :], 0.), 2)
            gdt = _rt.sum(_rt.where(valid, gp * a[None, :, :] + gb * decay, 0.), 2)
            gbasis = _rt.sum(gh * integral * x[:, :, None], 1)
            gc = _rt.sum(state * dy[:, :, None], 1)
            stride: _rt.constexpr = BATCH*T*H*N
            _rt.store(DX + atd, gx, md)
            _rt.store(DDT + atd, gdt, md)
            _rt.store(DBC + group*stride + atn, gbasis, mn)
            _rt.store(DBC + (_rt.cdiv(D, CH)+group)*stride + atn, gc, mn)
        _rt.store(DA + sidx, ga, smask)

    @triton.jit
    def delta_solve(L, RHS, SOL, N: _rt.constexpr, D: _rt.constexpr, ROWS: _rt.constexpr,
                    COLS: _rt.constexpr, TRANSPOSE: _rt.constexpr):
        g = _rt.program_id(0)
        i = _rt.arange(0, ROWS)
        j = _rt.program_id(1) * COLS + _rt.arange(0, COLS)
        ri = N-1-i if TRANSPOSE else i
        addr = (g*N + ri[:, None])*D + j[None, :]
        mask = (i[:, None] < N) & (j[None, :] < D)
        sol = _rt.load(RHS + addr, mask, 0.)
        for col in range(N-1):
            # In reverse row order L^T is again lower triangular.
            off = (g*N + N-1-col)*N + ri if TRANSPOSE else (g*N + ri)*N + col
            coeff = _rt.load(L + off, (col < i) & (i < N), 0.)
            pivot = _rt.sum(_rt.where(i[:, None] == col, sol, 0.), 0)
            sol -= coeff[:, None] * pivot[None, :]
        _rt.store(SOL + addr, sol, mask)

    return selective_fwd, selective_bwd, delta_solve


def recurrent_sm80_specs():
    """Offline SM80 compile coverage for training and partial chunks."""
    fwd, bwd, solve = _recurrent_jit()
    fp32 = '*fp32'
    for seq, heads, width, docs, tape in ((4096, 16, 64, False, True), (4096, 32, 80, True, True),
                                           (69, 2, 7, True, True), (69, 2, 7, True, False),
                                           (9, 16, 2, True, True)):
        base = dict(X=fp32, B=fp32, R=fp32, DT=fp32, A=fp32, DOC='*i64' if docs else fp32)
        meta = dict(BATCH=2, T=seq, H=heads, D=width, N=_STATES, NS=_STATES,
                    C=_SSM_CHUNK, CH=_SSM_CHANNELS, DOCS=docs)
        yield fwd, dict(base, Y=fp32, LAST=fp32, ENTRY=fp32), dict(meta, TAPE=tape), {}
        if tape:
            yield bwd, dict(base, ENTRY=fp32, DY=fp32, DLAST=fp32, DX=fp32, DDT=fp32, DBC=fp32, DA=fp32), meta, {}
    for n, d in ((32, 64), (32, 80), (5, 7), (1, 7), (9, 2)):
        for trans in (False, True):
            yield solve, dict(L=fp32, RHS=fp32, SOL=fp32), dict(N=n, D=d, ROWS=_pow2(n), COLS=16, TRANSPOSE=trans), {}
