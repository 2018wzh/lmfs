import os
from datetime import timedelta
from math import sqrt
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from a3.research.experts import PEER, SparseExperts, router_auxiliary
from a3.train.distributed import GradientReducer


class _Registry:
    def __init__(self, *, peer_side=4, width=8, moe_width=None, device='cpu'):
        self.preset = SimpleNamespace(width=width, ff=10, moe_width=moe_width, peer_side=peer_side)
        self.device = device
        self.weights = {}
        self.rng = torch.Generator().manual_seed(729)

    def _matrix(self, name, fan_in, fan_out, **_):
        weight = torch.randn(fan_out, fan_in, generator=self.rng).mul_(0.3).to(self.device).requires_grad_()
        self.weights[name] = weight
        return weight


def _moe(**registry_kwargs):
    registry = _Registry(**registry_kwargs)
    layer = SparseExperts(registry, 'm')
    with torch.no_grad():
        layer.router.zero_()
        layer.router[:, 0] = layer.router.new_tensor([1., 1., 1., -1., -1., -1., 0., 0.5])
        layer.router[0, 1] = 0.25
    return layer, registry.weights


def _double_weights(weights):
    return {name: value.detach().cpu().double().requires_grad_() for name, value in weights.items()}


def _pick(scores, k):
    # Independent lexicographic retrieval, including deterministic exact ties.
    flat = scores.detach().reshape(-1, scores.size(-1)).tolist()
    selected = [sorted(range(len(row)), key=lambda i: (-row[i], i))[:k] for row in flat]
    return torch.tensor(selected, dtype=torch.long).reshape(*scores.shape[:-1], k)


def _dense_routes(flat, router):
    logits = flat @ router.T
    picked = _pick(logits, 2)
    selected = logits.gather(1, picked)
    selected = (selected - selected.logsumexp(dim=1, keepdim=True)).exp()
    coefficients = torch.zeros_like(logits).scatter(1, picked, selected)
    fraction = torch.bincount(picked.flatten(), minlength=8).double() / picked.numel()
    probability = (logits - logits.logsumexp(dim=1, keepdim=True)).exp().mean(dim=0)
    aux = .08 * (fraction * probability).sum() + .001 * logits.logsumexp(dim=1).square().mean()
    return coefficients, aux, picked


def _dense_moe(x, weights):
    flat = x.reshape(-1, x.size(-1))
    coefficients, aux, picked = _dense_routes(flat, weights['m.router'])
    branches = []
    for i in range(8):
        prefix = f'm.experts.{i}'
        g = flat @ weights[f'{prefix}.gate'].T
        u = flat @ weights[f'{prefix}.up'].T
        branches.append((g * g.sigmoid() * u) @ weights[f'{prefix}.down'].T)
    output = (torch.stack(branches, dim=1) * coefficients.unsqueeze(-1)).sum(dim=1).reshape(x.shape)
    return output, aux, picked


def _bf16_stage(value):
    # Round the primal, with an identity pullback through the internal cast.
    return value.detach().bfloat16().to(value.dtype) + (value - value.detach())


def _staged_moe(x, weights):
    """Dense FP64 arithmetic with the grouped path's BF16 materializations."""
    flat = x.reshape(-1, x.size(-1))
    # Separate promotions model the two VJPs returned to the caller's dtype:
    # router (including aux) and the already combined expert dX.
    coefficients, aux, _ = _dense_routes(flat.double(), weights['m.router'])
    source = _bf16_stage(flat.double())
    branches = []
    for i in range(8):
        prefix = f'm.experts.{i}'
        gate, up, down = (_bf16_stage(weights[f'{prefix}.{kind}']) for kind in ('gate', 'up', 'down'))
        g, u = source @ gate.T, source @ up.T
        activated = _bf16_stage(g * g.sigmoid() * u)
        branches.append(_bf16_stage(activated @ down.T))
    out = (torch.stack(branches, dim=1) * coefficients.unsqueeze(-1)).sum(dim=1).reshape(x.shape)
    return out.to(x.dtype), aux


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
                stats = []
                output, _ = moe(x, training=True, route_stats=stats)
                second, _ = moe(-x, training=True, route_stats=stats)
                aux = router_auxiliary(stats)
                ref_second, ref_aux_second, _ = _dense_moe(-ref_full, ref)
                _close(output, expected.split((split, 5))[rank])
                _close(second, ref_second.split((split, 5))[rank])
                _close(aux, reference_aux + ref_aux_second)
                (output.square().sum() + .3 * second.square().sum() + len(x) * aux).backward()
                grads, _ = reducer.finish(torch.tensor(len(full)))
                ((expected.square().sum() + .3 * ref_second.square().sum()) / len(full)
                 + reference_aux + ref_aux_second).backward()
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


@pytest.mark.skipif(os.environ.get('A3_GPU_TESTS') != '1', reason='requires explicitly allocated CUDA devices')
def test_grouped_expert_tail_and_rerouting_match_dense_forward_and_vjp():
    moe, weights = _moe(width=35, moe_width=37, device='cuda')
    rng = torch.Generator().manual_seed(681)
    for tokens, dtype in ((37, torch.bfloat16), (19, torch.float32)):
        x = torch.randn(35, tokens, generator=rng).T * .2
        x[:, 0].abs_().add_(.5)
        x[:, 1].abs_().add_(.125)
        x[:2, 0].neg_()
        x = x.to(device='cuda', dtype=dtype).requires_grad_()
        ref_x = x.detach().cpu().double().requires_grad_()
        ref = _double_weights(weights)
        expected, ref_aux, selected = _dense_moe(ref_x, ref)
        assert set(selected.flatten().tolist()) == {0, 1, 3, 4}
        y, aux = moe(x, training=True)
        probe = torch.randn(y.shape, generator=rng)
        actual_grads = torch.autograd.grad((y.float() * probe.cuda()).sum() + aux, (x, *weights.values()))
        ref_grads = torch.autograd.grad((expected * probe).sum() + ref_aux, (ref_x, *ref.values()))
        torch.testing.assert_close(y.float().cpu(), expected.float(), atol=.007, rtol=.025)
        _close(aux.cpu(), ref_aux)
        for name, grad, grad_ref in zip(('dX', *weights), actual_grads, ref_grads, strict=True):
            torch.testing.assert_close(grad.float().cpu(), grad_ref.float(), atol=.007, rtol=.035,
                                       msg=lambda msg: f'{dtype}, {tokens} tokens, {name}: {msg}')
            if torch.count_nonzero(grad_ref) == 0:
                assert torch.count_nonzero(grad) == 0

        staged_x = x.detach().cpu().requires_grad_()
        staged_y, staged_aux = _staged_moe(staged_x, ref)
        staged_grads = torch.autograd.grad((staged_y.float() * probe).sum() + staged_aux,
                                           (staged_x, *ref.values()))
        for name, got, want in zip(('output', 'dX', *weights), (y, *actual_grads),
                                   (staged_y, *staged_grads), strict=True):
            # Allow last-bit BF16 store differences and FP32 reduction order.
            rtol = 2**-7 if got.dtype == torch.bfloat16 else .001
            torch.testing.assert_close(got.float().cpu(), want.float(), atol=.0005, rtol=rtol,
                                       msg=lambda msg: f'staged {dtype}, {tokens} tokens, {name}: {msg}')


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


def test_peer_block_merges_preserve_global_product_id_order_on_ties():
    registry = _Registry(peer_side=64)
    peer = PEER(registry, 'p')
    with torch.no_grad():
        peer.query.copy_(torch.eye(8))
        # Ties span several blocks and the highest scores can have large IDs.
        peer.left[:, 0] = torch.arange(64) % 11
        peer.right[:, 0] = torch.arange(64) % 13
    x = torch.tensor([[1., 1., -1., 1., 1., -1., 1., 0.],
                      [0., 0., 1., 2., 2., 1., -2., -1.]])
    ids, scores = peer._retrieve(x)
    full_scores = _dense_peer_scores(x.double(), _double_weights(registry.weights))
    picked = _pick(full_scores, 8)
    assert torch.equal(ids, picked)
    _close(scores, full_scores.gather(-1, picked))


def test_peer_ranks_fp32_product_ties_created_by_rounding():
    registry = _Registry(peer_side=9)
    peer = PEER(registry, 'p')
    with torch.no_grad():
        peer.query.copy_(torch.eye(8))
        peer.left.fill_(2. ** -26)
        peer.left[0].zero_()
        peer.right.zero_()
        peer.right[0].fill_(1.)
    x = torch.ones((1, 8), requires_grad=True)
    ids, scores = peer._retrieve(x)
    full_scores = _dense_peer_scores(x, registry.weights)
    expected_ids = _pick(full_scores, 8)
    assert expected_ids[0, 0].tolist() == [0, 9, 18, 27, 36, 45, 54, 63]
    assert torch.equal(ids, expected_ids)
    selected = full_scores.gather(-1, expected_ids)
    torch.testing.assert_close(scores, selected, atol=0., rtol=0.)
    probe = torch.arange(8, dtype=x.dtype)
    inputs = (x, peer.left, peer.right)
    for actual, expected in zip(torch.autograd.grad((scores * probe).sum(), inputs),
                                torch.autograd.grad((selected * probe).sum(), inputs)):
        torch.testing.assert_close(actual, expected)
    expected, _ = _dense_peer(x, registry.weights)
    _close(peer(x), expected)
