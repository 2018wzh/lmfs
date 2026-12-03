import math

import torch


def layer_norm(x, weight, bias):
    centered = x - x.mean(dim=-1, keepdim=True)
    inv = (centered.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
    normalized = centered * inv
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


class ReferenceOps:
    """CPU IEEE FP32 operations; explicit attention derivatives for small blocks."""

    @staticmethod
    def prepare_rhs(weight, role):
        return weight

    def mm(self, a, b, role):
        return a @ b

    def addmm(self, dst, a, b, role):
        dst.addmm_(a, b)

    def mm_into(self, out, a, b, role):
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
        scale = 1 / math.sqrt(q.shape[-1])
        # Bound score matrices independently of batch/head count; do not retain
        # them between forward and backward.
        rows = max(1, min(q.shape[-2], (1 << 20) // (q.shape[0] * q.shape[1] * k.shape[-2])))
        y = torch.empty_like(q)
        kt = k.transpose(-2, -1)
        for i in range(0, q.shape[-2], rows):
            tile = q[..., i:i + rows, :]
            y[..., i:i + rows, :] = reference_softmax((tile @ kt) * scale) @ v
        return y, (q, k, v, rows, scale)

    def attention_backward(self, dy, tape):
        q, k, v, rows, scale = tape
        dq, dk, dv = torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
        kt, vt = k.transpose(-2, -1), v.transpose(-2, -1)
        for i in range(0, q.shape[-2], rows):
            window = slice(i, i + rows)
            qt, dt = q[..., window, :], dy[..., window, :]
            p = reference_softmax((qt @ kt) * scale)
            dv.add_(p.transpose(-2, -1) @ dt)
            ds = reference_softmax_backward(dt @ vt, p) * scale
            dq[..., window, :] = ds @ k
            dk.add_(ds.transpose(-2, -1) @ qt)
        return dq, dk, dv
