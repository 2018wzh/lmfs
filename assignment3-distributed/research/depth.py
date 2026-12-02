"""CoLA, attention over residual depth, and normalized GPT building blocks."""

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
        return _DepthMix.apply(self.queries[index], *sources)

    def start(self, embedding):
        return _DepthState(self, embedding)


class _DepthState:
    def __init__(self, residuals, embedding):
        self.residuals = residuals
        self.completed = [embedding]
        self.partial = None
        self.index = 0

    def mix(self):
        """Read at the current depth, without including an empty partial block."""
        sources = self.completed if self.partial is None else [*self.completed, self.partial]
        return self.residuals.mix(sources, self.index)

    def append(self, branch):
        """Commit one raw sublayer output; embedding is a separate depth source."""
        self.index += 1
        size = self.residuals.block_size
        if size is None:
            self.completed.append(branch)
            return
        self.partial = branch if self.partial is None else self.partial + branch
        if self.index % size == 0:
            self.completed.append(self.partial)
            self.partial = None


def unit_norm(x, dim=-1):
    """Normalize nonzero vectors in FP32 (FP64 for a double input), leaving zero fixed."""
    value = x.to(_work_dtype(x))
    norm = torch.linalg.vector_norm(value, dim=dim, keepdim=True)
    return (value / norm.masked_fill(norm == 0, 1)).to(x.dtype)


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
