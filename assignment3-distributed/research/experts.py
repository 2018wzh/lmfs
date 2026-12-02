"""Token-choice SwiGLU experts and product-key single-neuron experts."""

import torch
import torch.distributed as dist

from ..train.ops import gelu, linear, swiglu


_MOE_EXPERTS = 8
_MOE_TOP = 2
_PEER_HEADS = 4
_PEER_TOP = 8


def _top_ids(scores, k):
    # Columns are in ascending ID order. Stability gives exact lexicographic
    # selection without perturbing scores or gradients at near-ties.
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :k]


def _router_aux(logits, counts):
    probability_sum = logits.softmax(dim=-1).sum(dim=0)
    z_sum = logits.logsumexp(dim=-1).square().sum()
    if dist.is_initialized() and dist.get_world_size() > 1:
        stats = torch.cat((counts.float(), probability_sum.detach(), z_sum.detach().reshape(1)))
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        global_counts, global_probabilities, global_z = stats.split((_MOE_EXPERTS, _MOE_EXPERTS, 1))
        dispatches = global_counts.sum()
        fraction = global_counts / dispatches.clamp_min(1)
        tokens = (dispatches / _MOE_TOP).clamp_min(1)
        global_aux = (0.01 * _MOE_EXPERTS * fraction.dot(global_probabilities) + 0.001 * global_z[0]) / tokens
        # The trainer multiplies each rank's mean by its actual token count
        # before gradient SUM / global tokens. Report the global objective,
        # but carry only this rank's token gradient through the detached SUM.
        local_aux = (0.01 * _MOE_EXPERTS * fraction.dot(probability_sum) + 0.001 * z_sum) / max(1, len(logits))
        return global_aux + (local_aux - local_aux.detach())
    tokens = max(1, len(logits))
    fraction = counts.float() / (_MOE_TOP * tokens)
    return (0.01 * _MOE_EXPERTS * fraction.dot(probability_sum) + 0.001 * z_sum) / tokens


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

    def __call__(self, x, *, training):
        flat = x.reshape(-1, x.size(-1))
        logits = flat.float() @ self.router.T
        ids = _top_ids(logits, _MOE_TOP)
        weights = logits.gather(-1, ids).softmax(dim=-1).flatten()

        # Group the 2*T routes once; only the eight small range boundaries
        # cross to the host for variable-sized GEMMs (one CUDA synchronization).
        sorted_ids, routes = ids.flatten().sort(stable=True)
        boundaries = torch.searchsorted(sorted_ids, torch.arange(_MOE_EXPERTS + 1, device=x.device))
        offsets = boundaries.tolist()
        output = torch.zeros_like(flat, dtype=torch.float32) if len(flat) else flat
        for i, (gate, up, down) in enumerate(self.experts):
            start, stop = offsets[i:i + 2]
            if start == stop:
                continue
            slots = routes[start:stop]
            rows = slots // _MOE_TOP
            active = flat.index_select(0, rows)
            branch = linear(swiglu(linear(active, gate), linear(active, up)), down)
            output.index_add_(0, rows, branch.float() * weights.index_select(0, slots)[:, None])
        aux = _router_aux(logits, boundaries.diff()) if training else logits.new_zeros(())
        return output.reshape(x.shape).to(x.dtype), aux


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
        k = min(_PEER_TOP, self.side)
        # Put sub-key IDs back into ascending order so that the flattened
        # Cartesian product is in product-ID order before stable reranking.
        i = _top_ids(left, k).sort(dim=-1).values
        j = _top_ids(right, k).sort(dim=-1).values
        candidate_scores = (left.gather(-1, i)[..., :, None] + right.gather(-1, j)[..., None, :]).flatten(-2)
        ranks = _top_ids(candidate_scores, min(_PEER_TOP, k * k))
        ids = i.gather(-1, ranks // k) * self.side + j.gather(-1, ranks % k)
        return ids, candidate_scores.gather(-1, ranks)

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
