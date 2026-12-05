"""CoLA, attention over residual depth, and normalized GPT building blocks."""

from functools import lru_cache

import torch

from ..train.ops import _work_dtype, linear


class CoLA:
    """A width-controlled low-rank projection with a nonlinearity between factors."""

    def __init__(self, m, prefix, in_dim, out_dim, *, residual=False):
        rank = max(1, m.preset.width // 4)
        std = (rank * (in_dim + out_dim)) ** -0.25
        self.a = m._matrix(f'{prefix}.a', in_dim, rank, std=std)
        self.b = m._matrix(f'{prefix}.b', rank, out_dim, std=std, residual=residual)

    def __call__(self, x):
        z = linear(x, self.a)
        zf = z.to(_work_dtype(z))
        return linear((zf * zf.sigmoid()).to(z.dtype), self.b)


class _DepthMix(torch.autograd.Function):
    """Retain per-source scalars, not a stack of hidden vectors at every depth."""

    @staticmethod
    def forward(ctx, query, *sources):
        if len(sources) == 1:
            ctx.save_for_backward(query)
            return sources[0]

        dtype = _work_dtype(sources[0])
        queryf = query.to(dtype)
        inv_rms, logits = [], []
        for source in sources:
            value = source.to(dtype)
            scale = torch.rsqrt(value.square().mean(-1) + 1e-5)
            inv_rms.append(scale)
            logits.append((value @ queryf) * scale)
        logits = torch.stack(logits)
        weights = logits.softmax(dim=0)
        mixed = sources[0].to(dtype) * weights[0].unsqueeze(-1)
        for source, weight in zip(sources[1:], weights[1:]):
            mixed.addcmul_(source.to(dtype), weight.unsqueeze(-1))
        ctx.save_for_backward(query, weights, logits, *inv_rms, *sources)
        return mixed.to(sources[0].dtype)

    @staticmethod
    def backward(ctx, grad):
        query, *saved = ctx.saved_tensors
        if not saved:
            return torch.zeros_like(query) if ctx.needs_input_grad[0] else None, grad

        weights, logits, *entries = saved
        depth = len(weights)
        inv_rms, sources = entries[:depth], entries[depth:]
        g = grad.to(weights.dtype)
        q = query.to(g.dtype)
        dots = torch.stack([(source.to(g.dtype) * g).sum(-1) for source in sources])
        dlogits = weights * (dots - (weights * dots).sum(0))
        dq = torch.zeros_like(q) if ctx.needs_input_grad[0] else None
        ds = []
        for i, source in enumerate(sources):
            value = source.to(g.dtype)
            ds_scaled = (dlogits[i] * inv_rms[i]).unsqueeze(-1)
            if dq is not None:
                dq.addmv_(value.reshape(-1, q.numel()).T, ds_scaled.reshape(-1))
            dv = None
            if ctx.needs_input_grad[i + 1]:
                # d RMSNorm(v)/dv times q: inv_rms * (q - v * logit * inv_rms / D).
                correction = (logits[i] * inv_rms[i] / q.numel()).unsqueeze(-1)
                dv = g * weights[i].unsqueeze(-1)
                dv.addcmul_(q - value * correction, ds_scaled)
                dv = dv.to(source.dtype)
            ds.append(dv)
        return dq.to(query.dtype) if dq is not None else None, *ds


def _use_depth_cuda(sources):
    first = sources[0]
    return (len(sources) > 1 and first.is_cuda and first.numel() > 0
            and first.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and all(x.shape == first.shape and x.dtype == first.dtype and x.device == first.device
                    for x in sources[1:]))


def _depth_tile(x):
    width = x.shape[-1]
    rows = x.numel() // width
    d = 1 << (width - 1).bit_length()
    r = min(8, max(1, 4096 // d))
    return ((rows + r - 1) // r,), (rows, width, r, d), 8 if r * d > 2048 else 4


def _prepare_depth_source(source):
    value = source.contiguous()
    inv = torch.empty(value.shape[:-1], device=value.device, dtype=torch.float32)
    grid, tile, warps = _depth_tile(value)
    with torch.cuda.device(value.device):
        _depth_jit()[0][grid](value, inv, *tile, num_warps=warps)
    return value, inv


def _mix_cached_depth(query, prepared):
    values, scales = zip(*prepared, strict=True)
    return _CudaDepthMix.apply(query.contiguous(), scales, *values)


class _CudaDepthMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, scales, *sources):
        first = sources[0]
        mixed = torch.empty(first.shape, dtype=torch.float32, device=first.device)
        grid, tile, warps = _depth_tile(first)
        stats = mixed.new_empty((2, tile[0]))
        pointers = torch.empty(2 * len(sources), dtype=torch.int64, device=first.device)
        _, pack, mix, _ = _depth_jit()
        with torch.cuda.device(first.device):
            pack[(1,)](pointers, sources + scales, (True,) * pointers.numel(), pointers.numel(), num_warps=1)
            mix[grid](first, pointers, query, mixed, stats, len(sources), *tile, num_warps=warps)
        ctx.save_for_backward(query, mixed, stats, *sources, *scales)
        return mixed.to(first.dtype)

    @staticmethod
    def backward(ctx, grad):
        query, mixed, stats, *saved = ctx.saved_tensors
        depth = len(saved) // 2
        sources = saved[:depth]
        first = sources[0]
        grid, tile, warps = _depth_tile(first)
        need_query = ctx.needs_input_grad[0]
        need_sources = ctx.needs_input_grad[2:]
        source_grads = tuple(torch.empty_like(x) if need else None for x, need in zip(sources, need_sources))
        query_parts = mixed.new_empty((grid[0], tile[1])) if need_query else None
        write_sources = any(need_sources)
        addresses = tuple(saved)
        live = (True,) * len(addresses)
        if write_sources:
            addresses += tuple(x if x is not None else first for x in source_grads)
            live += need_sources
        pointers = torch.empty(len(addresses), dtype=torch.int64, device=first.device)
        _, pack, _, vjp = _depth_jit()
        with torch.cuda.device(first.device):
            pack[(1,)](pointers, addresses, live, len(addresses), num_warps=1)
            vjp[grid](first, pointers, query, mixed, stats, grad.contiguous(), query_parts,
                      depth, *tile, need_query, write_sources, num_warps=warps)
        dq = query_parts.sum(0).to(query.dtype) if need_query else None
        return dq, None, *source_grads


@lru_cache(maxsize=1)
def _depth_jit():
    import triton
    global _dt, _depth_values
    import triton.language as _dt

    @triton.jit
    def inv_rms(X, INV, N: _dt.constexpr, D: _dt.constexpr, R: _dt.constexpr, W: _dt.constexpr):
        row = _dt.program_id(0) * R + _dt.arange(0, R)
        col = _dt.arange(0, W)
        pos = row[:, None].to(_dt.int64) * D + col[None, :]
        valid = (row[:, None] < N) & (col[None, :] < D)
        x = _dt.load(X + pos, valid, 0.).to(_dt.float32)
        inv = _dt.rsqrt(_dt.sum(x * x, 1) / D + 1e-5)
        _dt.store(INV + row, inv, row < N)

    @triton.jit
    def pack(TABLE, POINTERS, LIVE: _dt.constexpr, N: _dt.constexpr):
        # Pack pointers on device so capture/replay has no host transfer or staging lifetime.
        for i in _dt.static_range(N):
            addr = POINTERS[i].to(_dt.int64) if LIVE[i] else 0
            _dt.store(TABLE + i, addr)

    @triton.jit
    def _depth_values(X, TABLE, i, row, pos, valid, q, N: _dt.constexpr, S: _dt.constexpr):
        x = _dt.load(TABLE + i).to(X.dtype)
        scale = _dt.load(TABLE + S + i).to(_dt.pointer_type(_dt.float32))
        value = _dt.load(x + pos, valid, 0.).to(_dt.float32)
        inv = _dt.load(scale + row, row < N, 0.)
        score = _dt.sum(value * q[None, :], 1) * inv
        return value, inv, score

    @triton.jit
    def mix(X, TABLE, Q, Y, STATS, S: _dt.constexpr, N: _dt.constexpr, D: _dt.constexpr,
            R: _dt.constexpr, W: _dt.constexpr):
        row = _dt.program_id(0) * R + _dt.arange(0, R)
        col = _dt.arange(0, W)
        pos = row[:, None].to(_dt.int64) * D + col[None, :]
        valid = (row[:, None] < N) & (col[None, :] < D)
        q = _dt.load(Q + col, col < D, 0.).to(_dt.float32)
        peak = _dt.full((R,), -float('inf'), _dt.float32)
        total = _dt.full((R,), 0., _dt.float32)
        mixed = _dt.full((R, W), 0., _dt.float32)
        for i in range(S):
            value, _, score = _depth_values(X, TABLE, i, row, pos, valid, q, N, S)
            next_peak = _dt.maximum(peak, score)
            old = _dt.exp(peak - next_peak) * total
            new = _dt.exp(score - next_peak)
            total = old + new
            recip = 1. / total
            # Keep the mean normalized at each step to avoid overflowing a running numerator.
            mixed = (old * recip)[:, None] * mixed + (new * recip)[:, None] * value
            peak = next_peak
        recip = 1. / total
        _dt.store(Y + pos, mixed, valid)
        _dt.store(STATS + row, peak, row < N)
        _dt.store(STATS + N + row, recip, row < N)

    @triton.jit
    def vjp(X, TABLE, Q, Y, STATS, G, DQ, S: _dt.constexpr, N: _dt.constexpr,
            D: _dt.constexpr, R: _dt.constexpr, W: _dt.constexpr,
            NEED_Q: _dt.constexpr, NEED_SOURCE: _dt.constexpr):
        tile = _dt.program_id(0)
        row = tile * R + _dt.arange(0, R)
        col = _dt.arange(0, W)
        pos = row[:, None].to(_dt.int64) * D + col[None, :]
        valid = (row[:, None] < N) & (col[None, :] < D)
        q = _dt.load(Q + col, col < D, 0.).to(_dt.float32)
        g = _dt.load(G + pos, valid, 0.).to(_dt.float32)
        mixed = _dt.load(Y + pos, valid, 0.)
        mean_dot = _dt.sum(g * mixed, 1)
        peak = _dt.load(STATS + row, row < N, 0.)
        recip = _dt.load(STATS + N + row, row < N, 0.)
        dq = _dt.full((R, W), 0., _dt.float32)
        for i in range(S):
            value, inv, score = _depth_values(X, TABLE, i, row, pos, valid, q, N, S)
            weight = _dt.exp(score - peak) * recip
            ds = weight * (_dt.sum(value * g, 1) - mean_dot)
            scaled = (ds * inv)[:, None]
            if NEED_Q:
                dq += scaled * value
            if NEED_SOURCE:
                addr = _dt.load(TABLE + 2 * S + i)
                if addr != 0:
                    dst = addr.to(X.dtype)
                    dv = weight[:, None] * g + scaled * (q[None, :] - value * (score * inv / D)[:, None])
                    _dt.store(dst + pos, dv, valid)
        if NEED_Q:
            _dt.store(DQ + tile.to(_dt.int64) * D + col, _dt.sum(dq, 0), col < D)

    return inv_rms, pack, mix, vjp


class AttentionResiduals:
    """One pseudo-query per attention/FFN sublayer plus one for final readout."""

    def __init__(self, m, *, block_size):
        if block_size is not None and block_size < 1:
            raise ValueError('Attention residual block size must be positive')
        self.block_size = block_size
        width = m.preset.width
        self.queries = tuple(
            m._parameter(f'attnres.query.{i}', torch.zeros(width, dtype=torch.float32, device=m.device),
                         'gate', width, 1, residual=False)
            for i in range(2 * m.preset.layers + 1)
        )

    def mix(self, sources, index):
        """Mix the already-grouped sources for a sublayer or the final readout."""
        sources = tuple(sources)
        if _use_depth_cuda(sources):
            return _mix_cached_depth(self.queries[index], tuple(map(_prepare_depth_source, sources)))
        return _DepthMix.apply(self.queries[index], *sources)

    def start(self, embedding):
        return _DepthState(self, embedding)


class _DepthState:
    def __init__(self, residuals, embedding):
        self.residuals = residuals
        self.completed = [embedding]
        self.partial = None
        self.index = 0
        self._completed_cuda = []
        self._partial_cuda = None

    def mix(self):
        """Read at the current depth, without including an empty partial block."""
        sources = self.completed if self.partial is None else [*self.completed, self.partial]
        if _use_depth_cuda(sources):
            ready = self._completed_cuda
            for source in self.completed[len(ready):]:
                ready.append(_prepare_depth_source(source))
            if self.partial is not None:
                if self._partial_cuda is None:
                    self._partial_cuda = _prepare_depth_source(self.partial)
                ready = (*ready, self._partial_cuda)
            return _mix_cached_depth(self.residuals.queries[self.index], ready)
        return _DepthMix.apply(self.residuals.queries[self.index], *sources)

    def append(self, branch):
        """Commit one raw sublayer output; embedding is a separate depth source."""
        self.index += 1
        size = self.residuals.block_size
        if size is None:
            self.completed.append(branch)
            return
        self.partial = branch if self.partial is None else self.partial + branch
        self._partial_cuda = None
        if self.index % size == 0:
            self.completed.append(self.partial)
            self.partial = None


def unit_norm(x, dim=-1):
    """Normalize nonzero vectors in FP32 (FP64 for a double input), leaving zero fixed."""
    if x.numel() == 0:
        return x
    value = x.to(_work_dtype(x))
    # The positive scale cancels analytically; differentiating it only adds
    # cancellation error and a potentially overflowing reciprocal for tiny vectors.
    peak = torch.linalg.vector_norm(value.detach(), ord=float('inf'), dim=dim, keepdim=True)
    scaled = value / peak.masked_fill(peak == 0, 1)
    norm = torch.linalg.vector_norm(scaled, dim=dim, keepdim=True)
    return (scaled / norm.masked_fill(norm == 0, 1)).to(x.dtype)


def ngpt_residual(hidden, branch, alpha):
    """L2-normalized interpolation with a nonnegative, per-channel step."""
    hf = hidden.to(_work_dtype(hidden))
    update = unit_norm(branch.to(hf.dtype))
    return unit_norm(torch.lerp(hf, update, alpha.to(hf.dtype).abs())).to(hidden.dtype)


def ngpt_project_axis(projection):
    """Return the vector axis to project for a semantic [out, in] matrix."""
    return {
        'embedding': -1, 'readout': -1,
        'q': -1, 'k': -1, 'v': -1, 'o': 0,
        'gate': -1, 'up': -1, 'down': 0,
    }[projection]
