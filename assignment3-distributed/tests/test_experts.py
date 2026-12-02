from datetime import timedelta
from math import sqrt
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from a3.research.experts import PEER, SparseExperts
from a3.train.distributed import GradientReducer


class _Registry:
    def __init__(self, *, peer_side=4):
        self.preset = SimpleNamespace(width=8, ff=10, moe_width=None, peer_side=peer_side)
        self.weights = {}
        self.rng = torch.Generator().manual_seed(729)

    def _matrix(self, name, fan_in, fan_out, **_):
        weight = torch.randn(fan_out, fan_in, generator=self.rng).mul_(0.3).requires_grad_()
        self.weights[name] = weight
        return weight


def _moe():
    registry = _Registry()
    layer = SparseExperts(registry, 'm')
    with torch.no_grad():
        layer.router.zero_()
        layer.router[:, 0] = torch.tensor([1., 1., 1., -1., -1., -1., 0., 0.5])
        layer.router[0, 1] = 0.25
    return layer, registry.weights


def _double_weights(weights):
    return {name: value.detach().double().requires_grad_() for name, value in weights.items()}


def _pick(scores, k):
    # Independent lexicographic retrieval, including deterministic exact ties.
    flat = scores.detach().reshape(-1, scores.size(-1)).tolist()
    selected = [sorted(range(len(row)), key=lambda i: (-row[i], i))[:k] for row in flat]
    return torch.tensor(selected, dtype=torch.long).reshape(*scores.shape[:-1], k)


def _dense_moe(x, weights):
    flat = x.reshape(-1, x.size(-1))
    logits = flat @ weights['m.router'].T
    picked = _pick(logits, 2)
    selected = logits.gather(1, picked)
    selected = (selected - selected.logsumexp(dim=1, keepdim=True)).exp()
    coefficients = torch.zeros_like(logits).scatter(1, picked, selected)
    branches = []
    for i in range(8):
        prefix = f'm.experts.{i}'
        g = flat @ weights[f'{prefix}.gate'].T
        u = flat @ weights[f'{prefix}.up'].T
        branches.append((g * g.sigmoid() * u) @ weights[f'{prefix}.down'].T)
    output = (torch.stack(branches, dim=1) * coefficients.unsqueeze(-1)).sum(dim=1).reshape(x.shape)
    fraction = torch.bincount(picked.flatten(), minlength=8).double() / picked.numel()
    probability = (logits - logits.logsumexp(dim=1, keepdim=True)).exp().mean(dim=0)
    aux = .08 * (fraction * probability).sum() + .001 * logits.logsumexp(dim=1).square().mean()
    return output, aux, picked


def _close(actual, expected):
    torch.testing.assert_close(actual, expected.to(actual.dtype), atol=2e-7, rtol=2e-5)


def test_sparse_experts_matches_dense_fp64_with_exact_ties_and_empty_experts():
    moe, weights = _moe()
    rng = torch.Generator().manual_seed(801)
    x = torch.randn(2, 3, 8, generator=rng).transpose(0, 1)
    x[..., 0].abs_().add_(0.5)
    x[..., 1].abs_()
    x[0, 0, 1] = 0.
    x.requires_grad_()
    reference_x = x.detach().double().requires_grad_()
    reference = _double_weights(weights)
    expected, expected_aux, selected = _dense_moe(reference_x, reference)
    assert selected.tolist() == [[0, 1]] * 6

    y, aux = moe(x, training=True)
    assert aux.dtype is torch.float32
    _close(y, expected)
    _close(aux, expected_aux)
    probe = torch.randn(y.shape, generator=rng)
    ((y * probe).sum() + aux).backward()
    ((expected * probe).sum() + expected_aux).backward()
    _close(x.grad, reference_x.grad)
    for name, p in weights.items():
        if name.startswith(('m.experts.2.', 'm.experts.3.', 'm.experts.4.',
                            'm.experts.5.', 'm.experts.6.', 'm.experts.7.')):
            assert p.grad is None
            assert torch.count_nonzero(reference[name].grad) == 0
        else:
            _close(p.grad, reference[name].grad)

    validation, no_aux = moe(x.detach(), training=False)
    _close(validation, expected)
    assert no_aux.item() == 0.0


def test_shared_moe_gradients_add_across_calls_and_reroute():
    moe, weights = _moe()
    x = torch.linspace(0.4, 1.5, 24).reshape(3, 8).requires_grad_()
    first, aux1 = moe(x, training=True)
    second, aux2 = moe(-x + 0.1 * first, training=True)
    (second.square().sum() + first.sum() * 0.2 + aux1 + aux2).backward()

    x_ref = x.detach().double().requires_grad_()
    w1, w2 = _double_weights(weights), _double_weights(weights)
    h1, reg1, i1 = _dense_moe(x_ref, w1)
    h2, reg2, i2 = _dense_moe(-x_ref + 0.1 * h1, w2)
    assert i1.tolist() == [[0, 1]] * 3
    assert i2.tolist() == [[3, 4]] * 3
    (h2.square().sum() + h1.sum() * 0.2 + reg1 + reg2).backward()
    _close(first, h1)
    _close(second, h2)
    _close(x.grad, x_ref.grad)
    for name, w in weights.items():
        total = w1[name].grad + w2[name].grad
        _close(w.grad if w.grad is not None else torch.zeros_like(w), total)


def _check_expert_rank(rank, path):
    torch.set_num_threads(1)
    store = dist.FileStore(path, 2)
    dist.init_process_group('gloo', store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        for split in (2, 0):
            moe, weights = _moe()
            full = torch.linspace(0.4, 1.5, (split + 5) * 8).reshape(-1, 8)
            full[split:, 0].neg_()
            partitions = full.split((split, 5))
            x = partitions[rank].clone().requires_grad_()
            ref_full = full.double().requires_grad_()
            ref = _double_weights(weights)
            expected, reference_aux, _ = _dense_moe(ref_full, ref)

            # Only one rank evaluates. Starting any collective here breaks
            # the rendezvous because the other rank is already at the barrier.
            if rank == 0:
                val, no_aux = moe(full[:1], training=False)
                _close(val, expected[:1])
                assert no_aux.item() == 0.0
            dist.barrier()

            params = {name: SimpleNamespace(tensor=tensor) for name, tensor in weights.items()}
            reducer = GradientReducer(params, overlap=True, bucket_bytes=128)
            try:
                reducer.begin()
                reducer.final_microbatch()
                output, aux = moe(x, training=True)
                _close(output, expected.split((split, 5))[rank])
                _close(aux, reference_aux)
                (output.square().sum() + len(x) * aux).backward()
                grads, _ = reducer.finish(torch.tensor(len(full)))
                (expected.square().sum() / len(full) + reference_aux).backward()
                _close(x.grad / len(full), ref_full.grad.split((split, 5))[rank])
                for name, grad in grads.items():
                    _close(grad, ref[name].grad)
            finally:
                reducer.close()
    finally:
        dist.destroy_process_group()
        del store


def test_expert_aux_and_gradients_use_global_token_weighted_gloo_sum(tmp_path):
    mp.spawn(_check_expert_rank, args=(str(tmp_path / 'experts-store'),), nprocs=2)


def _dense_peer_scores(flat, weights):
    projected = (flat @ weights['p.query'].T).reshape(len(flat), 4, 2, -1)
    left = projected[:, :, 0] @ weights['p.left_keys'].T
    right = projected[:, :, 1] @ weights['p.right_keys'].T
    return (left.unsqueeze(-1) + right.unsqueeze(-2)).flatten(-2)


def _dense_peer(x, weights):
    flat = x.reshape(-1, x.size(-1))
    scores = _dense_peer_scores(flat, weights)
    picked = _pick(scores, 8)
    selected = scores.gather(-1, picked)
    selected = (selected - selected.logsumexp(dim=-1, keepdim=True)).exp()
    coefficients = torch.zeros_like(scores).scatter(-1, picked, selected).sum(dim=1)
    activation = flat @ weights['p.u'].T
    geg = 0.5 * activation * (1 + torch.erf(activation / sqrt(2)))
    return ((coefficients * geg) @ weights['p.v']).reshape(x.shape), picked


@pytest.mark.parametrize('tied', [False, True])
def test_peer_product_keys_and_shared_gradients_match_exhaustive_fp64(tied):
    registry = _Registry()
    peer = PEER(registry, 'p')
    weights = registry.weights
    if tied:
        with torch.no_grad():
            peer.left.zero_()
            peer.right.zero_()
    x = torch.tensor([[[1., 1., -2., 1., -1., .5, .25, -.5],
                       [-1., 1., 1., .25, -.5, -.25, 2., 1.],
                       [1., 0., 0., 0., 0., 1., 1., 1.]]], requires_grad=True)
    ref = _double_weights(weights)
    ref_x = x.detach().double().requires_grad_()
    expected, expected_ids = _dense_peer(ref_x, ref)
    ids, scores = peer._retrieve(x.flatten(0, 1))
    assert torch.equal(ids, expected_ids)
    _close(scores, _dense_peer_scores(ref_x.flatten(0, 1), ref).gather(-1, expected_ids))
    actual = peer(x)
    _close(actual, expected)
    probe = torch.linspace(-1., 1.1, actual.numel()).reshape(actual.shape)
    (actual * probe).sum().backward()
    (expected * probe).sum().backward()
    _close(x.grad, ref_x.grad)
    for name, p in weights.items():
        _close(p.grad, ref[name].grad)
    if tied:
        assert ids[0, 0].tolist() == list(range(8))
        assert peer.u.grad[:8].abs().sum() > 0
        assert peer.v.grad[:8].abs().sum() > 0
        assert torch.count_nonzero(peer.u.grad[8:]) == 0
        assert torch.count_nonzero(peer.v.grad[8:]) == 0


def test_peer_shortlists_preserve_global_product_id_order_on_ties():
    registry = _Registry(peer_side=64)
    peer = PEER(registry, 'p')
    with torch.no_grad():
        peer.query.copy_(torch.eye(8))
        # Ties span both score-sorted sublists. The largest scores need not
        # come from the lowest subkey IDs, nor from the Cartesian first slot.
        peer.left[:, 0] = torch.arange(64) % 11
        peer.right[:, 0] = torch.arange(64) % 13
    x = torch.tensor([[1., 1., -1., 1., 1., -1., 1., 0.],
                      [0., 0., 1., 2., 2., 1., -2., -1.]])
    ids, scores = peer._retrieve(x)
    full_scores = _dense_peer_scores(x.double(), _double_weights(registry.weights))
    picked = _pick(full_scores, 8)
    assert torch.equal(ids, picked)
    _close(scores, full_scores.gather(-1, picked))
