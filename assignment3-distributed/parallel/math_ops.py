import math

import torch


def layer_norm(x, weight, bias):
    root_eps = math.sqrt(1e-5)
    peak = torch.linalg.vector_norm(x, ord=math.inf, dim=-1, keepdim=True).clamp_min(root_eps)
    scaled = x / peak
    centered = scaled.sub_(scaled.mean(dim=-1, keepdim=True))
    # The RMS of centered inputs from [-1, 1] is at most 1. Restore
    # its original units before adding epsilon, even for constant rows.
    rms = torch.linalg.vector_norm(centered, dim=-1, keepdim=True) / math.sqrt(x.shape[-1])
    rms = rms.clamp_max(1) * peak
    std = torch.hypot(rms, torch.full_like(rms, root_eps))
    inv = std.reciprocal()
    normalized = centered / (std / peak)
    return normalized * weight + bias, (normalized, inv)


def layer_norm_backward(dy, weight, tape):
    normalized, inv = tape
    dims = tuple(range(dy.ndim - 1))
    dw = (dy * normalized).sum(dim=dims) if dims else dy * normalized
    db = dy.sum(dim=dims) if dims else dy
    g = dy * weight
    dx = (g - g.mean(dim=-1, keepdim=True)
          - normalized * (g * normalized).mean(dim=-1, keepdim=True)) * inv
    return dx, dw, db


def exact_gelu(z):
    return (0.5 * z) * (1.0 + torch.erf(z * math.sqrt(0.5)))


def exact_gelu_backward(z, dy):
    cdf = 0.5 * (1.0 + torch.erf(z * math.sqrt(0.5)))
    pdf = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    return dy * (cdf + z * pdf)


def reference_softmax(scores):
    probs = (scores - scores.amax(dim=-1, keepdim=True)).exp()
    return probs / probs.sum(dim=-1, keepdim=True)


def reference_softmax_backward(dp, probs):
    return probs * (dp - (probs * dp).sum(dim=-1, keepdim=True))


def _projection_check_out(out, shape, device, dtype):
    if out.shape != shape or out.device != device or out.dtype != dtype:
        raise ValueError('out must match the GEMM shape, device, and dtype')
    if out.layout != torch.strided or out.is_conj() or out.is_neg():
        raise ValueError('out must have a writable strided layout')
    m, n = shape
    if not (m and n) or out.is_contiguous():
        return
    s0, s1 = out.stride()
    if (m > 1 and s0 == 0) or (n > 1 and s1 == 0):
        raise ValueError('out must have non-overlapping elements')
    if m > 1 and n > 1:
        gcd = math.gcd(s0, s1)
        if s1 // gcd < m and s0 // gcd < n:
            raise ValueError('out must have non-overlapping elements')


class ReferenceOps:
    """CPU IEEE FP32 operations; explicit attention derivatives for small blocks."""

    @staticmethod
    def prepare_rhs(weight, role):
        return weight

    def mm(self, a, b, role):
        return a @ b

    def addmm(self, dst, a, b, role):
        _projection_check_out(dst, (a.shape[0], b.shape[1]), a.device, a.dtype)
        dst.addmm_(a, b)

    def mm_into(self, out, a, b, role):
        _projection_check_out(out, (a.shape[0], b.shape[1]), a.device, a.dtype)
        return torch.mm(a, b, out=out)

    def linear_gelu(self, a, b):
        z = self.mm(a, b, 'forward')
        return z, self.gelu(z)

    def gelu_backward_pair(self, z, dy):
        dz = self.gelu_backward(z, dy)
        return dz, dz.T

    gelu = staticmethod(exact_gelu)
    gelu_backward = staticmethod(exact_gelu_backward)

    def attention(self, q, k, v):
        kv_heads = k.shape[1]
        if (not kv_heads or q.shape[1] % kv_heads or q.shape[0] != k.shape[0]
                or k.shape[:3] != v.shape[:3] or q.shape[-1] != k.shape[-1]):
            raise ValueError('attention requires matching batches and an integer number of query heads per KV head')
        groups = q.shape[1] // kv_heads
        scale = 1 / math.sqrt(q.shape[-1])
        # A strided selection pairs one query per KV head without copying K/V.
        # Bound the temporary score matrix and recompute it in backward.
        rows = max(1, min(q.shape[-2], (1 << 20) // max(1, q.shape[0] * kv_heads * k.shape[-2])))
        y = torch.empty_like(q) if q.shape[-1] == v.shape[-1] else q.new_empty((*q.shape[:-1], v.shape[-1]))
        kt = k.transpose(-2, -1)
        for group in range(groups):
            heads = slice(group, None, groups)
            for i in range(0, q.shape[-2], rows):
                window = slice(i, i + rows)
                y[:, heads, window] = reference_softmax((q[:, heads, window] @ kt) * scale) @ v
        return y, (q, k, v, rows, scale)

    def attention_backward(self, dy, tape):
        q, k, v, rows, scale = tape
        dq, dk, dv = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
        kt, vt = k.transpose(-2, -1), v.transpose(-2, -1)
        groups = q.shape[1] // k.shape[1]
        for group in range(groups):
            heads = slice(group, None, groups)
            for i in range(0, q.shape[-2], rows):
                window = slice(i, i + rows)
                qt, dt = q[:, heads, window], dy[:, heads, window]
                p = reference_softmax((qt @ kt) * scale)
                dv.add_(p.transpose(-2, -1) @ dt)
                ds = reference_softmax_backward(dt @ vt, p) * scale
                dq[:, heads, window] = ds @ k
                dk.add_(ds.transpose(-2, -1) @ qt)
        return dq, dk, dv
