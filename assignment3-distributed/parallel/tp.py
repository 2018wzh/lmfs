import torch
import torch.distributed as dist

from .kernels import CUDAOps
from .math_ops import layer_norm, layer_norm_backward


_TP_LN1 = ('ln1.weight', 'ln1.bias')
_TP_LN2 = ('ln2.weight', 'ln2.bias')
_TP_QKV = ('attn.q_proj.weight', 'attn.k_proj.weight', 'attn.v_proj.weight')
_TP_OUT = 'attn.out_proj.weight'
_TP_FC1 = 'ffn.fc1.weight'
_TP_FC2 = 'ffn.fc2.weight'
TP_NAMES = _TP_LN1 + _TP_LN2 + _TP_QKV + (_TP_OUT, _TP_FC1, _TP_FC2)


def tp_shard_dims():
    return dict.fromkeys((*_TP_QKV, _TP_FC1), 0) | dict.fromkeys((_TP_OUT, _TP_FC2), 1)


def _tp_token_parts(n_tokens, row_chunks):
    chunks = min(n_tokens, row_chunks)
    return tuple(slice(i * n_tokens // chunks, (i + 1) * n_tokens // chunks) for i in range(chunks))


def _tp_head_dim(width, n_heads, *, cuda_attention):
    if type(n_heads) is not int or n_heads <= 0 or width <= 0 or width % n_heads:
        raise ValueError('Invalid TP dimensions or indivisible sharding')
    head_dim = width // n_heads
    if cuda_attention and head_dim > 256:
        raise ValueError('CUDA TP attention requires head_dim <= 256')
    return head_dim


def _tp_heads(rows, batch, tokens, head_dim):
    return rows.unflatten(0, (batch, tokens)).unflatten(-1, (-1, head_dim)).transpose(1, 2)


def _tp_qkv_heads(x, weights, batch, tokens, head_dim, ops, pack_qkv):
    if pack_qkv:
        # The three independent weight shards require one local packing copy per call.
        # Splitting the projected features keeps the packed token stride for attention.
        projections = ops.mm(x, torch.cat(weights, dim=0).T, 'forward').chunk(3, dim=-1)
    else:
        projections = (ops.mm(x, w.T, 'forward') for w in weights)
    return tuple(_tp_heads(rows, batch, tokens, head_dim) for rows in projections)


def _tp_head_rows(heads, part):
    """Pack only the requested token rows for a projection GEMM."""
    rows = heads.transpose(1, 2)
    _, tokens, n_head, head_dim = rows.shape
    first, lo = divmod(part.start, tokens)
    last, hi = divmod(part.stop - 1, tokens)
    if first == last:
        rows = rows[first, lo:hi + 1]
    elif lo == 0 and hi + 1 == tokens:
        rows = rows[first:last + 1]
    else:
        index = torch.arange(part.start, part.stop, device=heads.device)
        rows = rows[index // tokens, index % tokens]
    return rows.reshape(-1, n_head * head_dim)


def _tp_place_rows(dst, part, value):
    if dst is None:
        return value
    dst[part].copy_(value)
    return dst


def _tp_row_forward(x, weight, residual, parts, ops, row_sum, row_overlap):
    out = (torch.empty_like(residual, memory_format=torch.contiguous_format)
           if row_overlap or len(parts) > 1 else None)
    pending = [] if row_overlap else None
    for part in parts:
        partial = (ops.mm(x[part], weight.T, 'forward').contiguous() if out is None
                   else ops.mm_into(out[part], x[part], weight.T, 'forward'))
        if pending is not None:
            pending.append((partial, dist.all_reduce(partial, op=dist.ReduceOp.SUM, async_op=True)))
            continue
        if row_sum is None:
            dist.all_reduce(partial, op=dist.ReduceOp.SUM)
        else:
            partial = row_sum(partial)
        if out is None:
            return partial.add_(residual[part])
        torch.add(partial, residual[part], out=out[part])
    if pending is not None:
        for _, work in pending:
            work.wait()
        out.add_(residual)
    return out


def _tp_accumulate_dw(dw, dy, x, ops):
    if dw is None:
        return ops.mm(dy.T, x, 'dw')
    ops.addmm(dw, dy.T, x, 'dw')
    return dw


def _tp_ffn_backward(x, z, activated, w1, w2, parts, ops, overlap, sum_ffn_backward):
    dx = torch.empty_like(x) if len(parts) > 1 else None
    dw1 = dw2 = None
    if sum_ffn_backward:
        # dOut is all ones: dH repeats the W2 column sums at every token,
        # and dW2 repeats the token sum of H at every output feature.
        dh_row = w2.sum(dim=0, dtype=torch.float32)
        dw2 = activated.sum(dim=0, dtype=torch.float32).expand_as(w2).contiguous()
    else:
        dout = x.new_ones((max(part.stop - part.start for part in parts), w2.shape[0]))
    for part in parts:
        if sum_ffn_backward:
            dh = dh_row.expand_as(z[part])
        else:
            upstream = dout[:part.stop - part.start]
            dh = ops.mm(upstream, w2, 'dx')
        dz = ops.gelu_backward(z[part], dh)
        del dh
        dx_part = ops.mm(dz, w1, 'dx').contiguous()
        work = dist.all_reduce(dx_part, op=dist.ReduceOp.SUM, async_op=overlap)
        dw1 = _tp_accumulate_dw(dw1, dz, x[part], ops)
        if not sum_ffn_backward:
            dw2 = _tp_accumulate_dw(dw2, upstream, activated[part], ops)
        if work is not None:
            work.wait()
        dx = _tp_place_rows(dx, part, dx_part)
    return dx, dw1, dw2


def _tp_row_backward(dy, x, weight, parts, ops):
    dx = torch.empty_like(x) if len(parts) > 1 else None
    dw = None
    for part in parts:
        dx = _tp_place_rows(dx, part, ops.mm(dy[part], weight, 'dx'))
        dw = _tp_accumulate_dw(dw, dy[part], x[part], ops)
    return dx, dw


def _tp_qkv_backward(d_heads, x, weights, parts, ops, overlap):
    dx = torch.empty_like(x) if len(parts) > 1 else None
    dw = [None, None, None]
    for part in parts:
        d_projections = tuple(_tp_head_rows(d_head, part) for d_head in d_heads)
        dq, dk, dv = d_projections
        wq, wk, wv = weights
        dx_part = ops.mm(dq, wq, 'dx').contiguous()
        ops.addmm(dx_part, dk, wk, 'dx')
        ops.addmm(dx_part, dv, wv, 'dx')
        # All three branches share the normalized input; reduce their sum once.
        work = dist.all_reduce(dx_part, op=dist.ReduceOp.SUM, async_op=overlap)
        for i, dy in enumerate(d_projections):
            dw[i] = _tp_accumulate_dw(dw[i], dy, x[part], ops)
        if work is not None:
            work.wait()
        dx = _tp_place_rows(dx, part, dx_part)
    return dx, dw


@torch.no_grad()
def tp_forward_backward(x, weights, n_heads, ops, *, row_chunks=1, overlap=False, row_sum=None,
                        row_overlap=False, pack_qkv=False, sum_ffn_backward=False):
    """Run a pre-LN block on local shards and backpropagate ``out.sum()``.

    ``x`` and the affine LayerNorm weights are replicated. Each rank owns
    whole attention heads and its matching output columns, plus an FFN shard.
    Head-local projection follows Shoeybi et al., Megatron-LM (arXiv:1909.08053).
    ``pack_qkv=True`` selects our single-packed-GEMM forward variant; backward
    uses the original Q, K and V shards and returns their gradients separately.
    Independently, ``sum_ffn_backward=True`` uses the all-ones derivative of
    ``out.sum()`` to compute the final FFN projection gradients by FP32 sums.
    """
    if row_chunks not in (1, 2, 4):
        raise ValueError('row_chunks must be 1, 2, or 4')
    if row_overlap and (row_chunks == 1 or row_sum is not None):
        raise ValueError('TP row overlap requires more than one row chunk and standard distributed SUM')
    batch, tokens, width = x.shape
    head_dim = _tp_head_dim(width, n_heads, cuda_attention=isinstance(ops, CUDAOps))
    parts = _tp_token_parts(batch * tokens, row_chunks)
    rows = x.reshape(-1, width)
    wqkv = tuple(weights[name] for name in _TP_QKV)
    wo, w1, w2 = (weights[name] for name in (_TP_OUT, _TP_FC1, _TP_FC2))
    ln1_w, ln1_b = (weights[name] for name in _TP_LN1)
    ln2_w, ln2_b = (weights[name] for name in _TP_LN2)

    x1, ln1_tape = layer_norm(rows, ln1_w, ln1_b)
    attention, tape = ops.attention(*_tp_qkv_heads(x1, wqkv, batch, tokens, head_dim, ops, pack_qkv))
    attention = _tp_head_rows(attention, slice(0, batch * tokens))
    mid = _tp_row_forward(attention, wo, rows, parts, ops, row_sum, row_overlap)
    del rows
    x2, ln2_tape = layer_norm(mid, ln2_w, ln2_b)
    z, activated = ops.linear_gelu(x2, w1.T)
    out = _tp_row_forward(activated, w2, mid, parts, ops, row_sum, row_overlap)
    del mid

    dx2, dw1, dw2 = _tp_ffn_backward(x2, z, activated, w1, w2, parts, ops, overlap, sum_ffn_backward)
    del x2, z, activated
    dmid, dln2_w, dln2_b = layer_norm_backward(dx2, ln2_w, ln2_tape)
    del dx2, ln2_tape
    dmid.add_(1)  # residual from out to mid
    d_attn, dwo = _tp_row_backward(dmid, attention, wo, parts, ops)
    del attention
    d_heads = ops.attention_backward(_tp_heads(d_attn, batch, tokens, head_dim), tape)
    del d_attn, tape
    dx1, dwqkv = _tp_qkv_backward(d_heads, x1, wqkv, parts, ops, overlap)
    del d_heads, x1
    dx, dln1_w, dln1_b = layer_norm_backward(dx1, ln1_w, ln1_tape)
    dx.add_(dmid)  # residual from mid to x
    grads = dict(zip(TP_NAMES, (dln1_w, dln1_b, dln2_w, dln2_b, *dwqkv, dwo, dw1, dw2), strict=True))
    return out.view_as(x), dx.view_as(x), grads
