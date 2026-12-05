"""Token-choice SwiGLU experts and product-key single-neuron experts."""

import torch
import torch.distributed as dist

from ..train.ops import gelu, linear, swiglu
from .expert_kernels import grouped_experts, pointer_table


_MOE_EXPERTS = 8
_MOE_TOP = 2
_PEER_HEADS = 4
_PEER_TOP = 8
_PEER_BLOCK = 8


def _top_ids(scores, k):
    # Tied scores enter in ascending ID order. Stability keeps their exact
    # lexicographic order without perturbing scores or near-ties.
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :k]


def router_auxiliary(route_stats):
    """Sum the layer objectives using one statistics reduction per microbatch."""
    if not route_stats:
        return None
    counts, probabilities, z = zip(*route_stats)
    counts = torch.stack(counts)
    probabilities = torch.stack(probabilities)
    z = torch.stack(z)
    local_dispatches = counts.sum(dim=-1)
    local_tokens = (local_dispatches // _MOE_TOP).clamp_min(1)

    def numerator(fraction, probability_sum, z_sum):
        return 0.01 * _MOE_EXPERTS * (fraction * probability_sum).sum(dim=-1) + 0.001 * z_sum

    if dist.is_initialized() and dist.get_world_size() > 1:
        packed = torch.cat((counts.float(), probabilities.detach(), z.detach()[:, None]), dim=-1)
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        global_counts, global_probabilities, global_z = packed.split((_MOE_EXPERTS, _MOE_EXPERTS, 1), dim=-1)
        global_dispatches = global_counts.sum(dim=-1)
        fraction = global_counts / global_dispatches.clamp_min(1)[:, None]
        global_tokens = (global_dispatches / _MOE_TOP).clamp_min(1)
        global_aux = numerator(fraction, global_probabilities, global_z[:, 0]) / global_tokens
        # Training multiplies each rank's mean by its local token count before
        # gradient SUM / global tokens. The detached SUM sets only the value.
        local_aux = (numerator(fraction, probabilities, z) / local_tokens).sum()
        return global_aux.sum() + (local_aux - local_aux.detach())
    fraction = counts.float() / local_dispatches.clamp_min(1)[:, None]
    return (numerator(fraction, probabilities, z) / local_tokens).sum()


class SparseExperts:
    """Replicated experts with dropless top-2 routing; call eagerly in training."""

    def __init__(self, m, prefix):
        p = m.preset
        hidden = max(1, p.ff // 2) if p.moe_width is None else p.moe_width
        self.router = m._matrix(f'{prefix}.router', p.width, _MOE_EXPERTS)
        self.experts = tuple((
            m._matrix(f'{prefix}.experts.{i}.gate', p.width, hidden),
            m._matrix(f'{prefix}.experts.{i}.up', p.width, hidden),
            m._matrix(f'{prefix}.experts.{i}.down', hidden, p.width, residual=True),
        ) for i in range(_MOE_EXPERTS))
        self._leaves = tuple(leaf for projection in zip(*self.experts) for leaf in projection)
        self._pointers = pointer_table(self._leaves) if self.router.is_cuda else None

    def __call__(self, x, *, training, route_stats=None):
        flat = x.reshape(-1, x.size(-1))
        logits = flat.float() @ self.router.T
        ids = _top_ids(logits, _MOE_TOP)
        weights = logits.gather(-1, ids).softmax(dim=-1).flatten()

        sorted_ids, routes = ids.flatten().sort(stable=True)
        boundaries = torch.searchsorted(sorted_ids, torch.arange(_MOE_EXPERTS + 1, device=x.device),
                                        out_int32=True)
        if not len(flat):
            output = flat
        elif x.is_cuda:
            output = grouped_experts(flat, routes, boundaries, weights, self._pointers, self._leaves)
        else:
            output = self._cpu_forward(flat, routes, boundaries.tolist(), weights)
        if training:
            stats = (boundaries.diff(), logits.softmax(dim=-1).sum(dim=0), logits.logsumexp(dim=-1).square().sum())
            if route_stats is None:
                aux = router_auxiliary([stats])
            else:
                route_stats.append(stats)
                aux = None
        else:
            aux = logits.new_zeros(()) if route_stats is None else None
        return output.reshape(x.shape).to(x.dtype), aux

    def _cpu_forward(self, flat, routes, offsets, weights):
        output = torch.zeros_like(flat, dtype=torch.float32)
        for i, (gate, up, down) in enumerate(self.experts):
            start, stop = offsets[i:i + 2]
            if start == stop:
                continue
            slots = routes[start:stop]
            rows = slots // _MOE_TOP
            active = flat.index_select(0, rows)
            branch = linear(swiglu(linear(active, gate), linear(active, up)), down)
            output.index_add_(0, rows, branch.float() * weights.index_select(0, slots)[:, None])
        return output


class PEER:
    """Four query heads sharing two key sets and one pool of scalar-GeLU experts."""

    def __init__(self, m, prefix):
        width = m.preset.width
        self.side = m.preset.peer_side
        self.key_width = max(1, width // (2 * _PEER_HEADS))
        self.query = m._matrix(f'{prefix}.query', width, 2 * _PEER_HEADS * self.key_width)
        self.left = m._matrix(f'{prefix}.left_keys', self.key_width, self.side)
        self.right = m._matrix(f'{prefix}.right_keys', self.key_width, self.side)
        self.u = m._matrix(f'{prefix}.u', width, self.side**2, std=width**-0.5)
        self.v = m._matrix(f'{prefix}.v', width, self.side**2, std=width**-0.5, residual=True)

    def _retrieve(self, flat):
        queries = linear(flat, self.query).reshape(len(flat), _PEER_HEADS, 2, self.key_width).float()
        left, right = queries.unbind(dim=2)
        left, right = left @ self.left.T, right @ self.right.T
        # Rank the actual rounded FP32 sums, so sub-key scores that become
        # tied only after addition can still win by global product ID.
        # Only the final winners need an autograd edge to their two keys.
        with torch.no_grad():
            scores = ids = None
            for start in range(0, self.side, _PEER_BLOCK):
                block = (left[..., start:start + _PEER_BLOCK, None] + right[..., None, :]).flatten(-2)
                ranks = _top_ids(block, min(_PEER_TOP, block.size(-1)))
                candidate_scores, candidate_ids = block.gather(-1, ranks), ranks + start * self.side
                if scores is None:
                    scores, ids = candidate_scores, candidate_ids
                else:
                    # All earlier block IDs precede the current ones, so a
                    # stable score merge also preserves the ID tie-break.
                    candidates = torch.cat((scores, candidate_scores), dim=-1)
                    ranks = _top_ids(candidates, _PEER_TOP)
                    scores = candidates.gather(-1, ranks)
                    ids = torch.cat((ids, candidate_ids), dim=-1).gather(-1, ranks)
        return ids, left.gather(-1, ids // self.side) + right.gather(-1, ids % self.side)

    def __call__(self, x):
        flat = x.reshape(-1, x.size(-1))
        ids, scores = self._retrieve(flat)
        picked = ids.flatten()
        tokens, width = flat.shape
        u = self.u.index_select(0, picked).to(flat.dtype).reshape(tokens, _PEER_HEADS * ids.size(-1), width)
        scalars = torch.bmm(u, flat.unsqueeze(-1)).reshape_as(scores)
        weights = gelu(scalars).float().mul(scores.softmax(dim=-1)).to(flat.dtype).flatten(1)
        v = self.v.index_select(0, picked).to(flat.dtype).reshape_as(u)
        return torch.bmm(weights.unsqueeze(1), v).reshape(x.shape)
