from datetime import timedelta
from itertools import product
from math import sqrt

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from a3.assets import TP_NAMES as ASSET_TP_NAMES
from a3.parallel import workers
from a3.parallel.math_ops import ReferenceOps
from a3.parallel.tp import TP_NAMES, tp_forward_backward, tp_shard_dims


def _tp_case(batch, tokens):
    dim, n_heads, d_ff = 32, 16, 40
    rng = torch.Generator().manual_seed(6336)

    def random(*shape):
        return torch.randn(shape, generator=rng)

    # Transpose the leading dimensions to exercise token order after packing.
    x = random(tokens, batch, dim).transpose(0, 1)
    weights = {
        'ln1.weight': 1 + 0.2 * random(dim),
        'ln1.bias': 0.2 * random(dim),
        'ln2.weight': 1 + 0.2 * random(dim),
        'ln2.bias': 0.2 * random(dim),
        'attn.q_proj.weight': random(dim, dim) / sqrt(dim),
        'attn.k_proj.weight': random(dim, dim) / sqrt(dim),
        'attn.v_proj.weight': random(dim, dim) / sqrt(dim),
        'attn.out_proj.weight': random(dim, dim) / sqrt(dim),
        'ffn.fc1.weight': random(d_ff, dim) / sqrt(dim),
        'ffn.fc2.weight': random(dim, d_ff) / sqrt(d_ff),
    }
    return x, weights, n_heads


def _tp_oracle(x, weights, n_heads):
    x = x.double().requires_grad_()
    weights = {name: w.double().requires_grad_() for name, w in weights.items()}
    batch, tokens, dim = x.shape

    def project(name, y):
        return F.linear(y, weights[name + '.weight'])

    def norm(name, y):
        return F.layer_norm(y, (dim,), weights[name + '.weight'], weights[name + '.bias'], eps=1e-5)

    def split(y):
        return y.reshape(batch, tokens, n_heads, dim // n_heads).transpose(1, 2)

    norm1 = norm('ln1', x)
    q, k, v = (split(project(f'attn.{name}_proj', norm1)) for name in ('q', 'k', 'v'))
    attended = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    attended = attended.transpose(1, 2).reshape_as(x)
    mid = x + project('attn.out_proj', attended)
    out = mid + project('ffn.fc2', F.gelu(project('ffn.fc1', norm('ln2', mid)), approximate='none'))
    dx, *grads = torch.autograd.grad(out.sum(), (x, *weights.values()))
    return out.detach(), dx, dict(zip(weights, grads, strict=True))


def _tp_copy_sum(partial):
    # A row SUM backend can return new storage instead of mutating its input.
    assert partial.is_contiguous()
    reduced = partial.clone()
    dist.all_reduce(reduced)
    return reduced


def _tp_rank(rank, store_path):
    torch.set_num_threads(1)
    store = dist.FileStore(store_path, 2)
    dist.init_process_group('gloo', store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        shard_dims = tp_shard_dims()
        for batch, tokens, modes in (
            (2, 5, [(chunks, overlap, False) for chunks in (1, 2, 4) for overlap in (False, True)]),
            (3, 3, [(4, True, False), (2, False, True), (4, True, True)]),  # uneven chunks across batches
            (1, 1, [(4, True, False), (4, False, True)]),  # no empty chunks when the input has fewer rows
        ):
            x, full, n_heads = _tp_case(batch, tokens)
            expected_out, expected_dx, expected_grads = _tp_oracle(x, full, n_heads)

            def local(name, w):
                return w.chunk(2, dim=shard_dims[name])[rank] if name in shard_dims else w

            shards = {name: local(name, w).contiguous() for name, w in full.items()}
            for (chunks, overlap, row_overlap), pack_qkv, sum_ffn in product(modes, (False, True), (False, True)):
                out, dx, grads = tp_forward_backward(
                    x, shards, n_heads, ReferenceOps(), row_chunks=chunks, overlap=overlap,
                    row_sum=_tp_copy_sum if overlap and not row_overlap else None, row_overlap=row_overlap,
                    pack_qkv=pack_qkv, sum_ffn_backward=sum_ffn,
                )
                assert set(grads) == set(expected_grads)
                assert grads['ffn.fc2.weight'].is_contiguous()
                expected = {'out': expected_out, 'dx': expected_dx}
                expected.update({name: local(name, grad) for name, grad in expected_grads.items()})
                for name, actual in {'out': out, 'dx': dx, **grads}.items():
                    torch.testing.assert_close(
                        actual, expected[name].float(), rtol=2e-5, atol=2e-5,
                        msg=lambda msg: (f'{name} rank={rank} chunks={chunks} overlap={overlap}/{row_overlap} '
                                         f'pack_qkv={pack_qkv} sum_ffn_backward={sum_ffn}: {msg}'),
                    )
    finally:
        dist.destroy_process_group()
        del store


def test_tp_matches_independent_autograd_on_both_ranks(tmp_path):
    assert TP_NAMES == ASSET_TP_NAMES
    mp.spawn(_tp_rank, args=(str(tmp_path / 'rendezvous'),), nprocs=2)


@pytest.mark.parametrize('head_dim,backend,accepted', (
    (256, 'nccl', True), (257, 'nccl', False), (257, 'gloo', True),
))
def test_tp_head_dim_checked_before_group(monkeypatch, head_dim, backend, accepted):
    class GroupReached(Exception):
        pass

    def enter_group(*args):
        raise GroupReached

    monkeypatch.setattr(workers, 'parallel_group', enter_group)
    config = {'B': 1, 'T': 1, 'd_model': 2 * head_dim, 'd_ff': 2, 'n_heads': 2}
    expected = pytest.raises(GroupReached) if accepted else pytest.raises(ValueError, match='head_dim <= 256')
    with expected:
        workers.run_parallel('tp', 0, 2, None, config, backend=backend)
