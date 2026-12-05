import math
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from a3.presets import PRESETS, Preset
from a3.train import ops
from a3.train.model import Model


def _preset(**changes):
    return replace(Preset('model-test', 4, 16, 4, 23, vocab=19, seq=9), **changes)


def _grads(y, xs, dy=None):
    return torch.autograd.grad(y, xs, grad_outputs=dy, retain_graph=True)


def _oracle_attention(q, k, v, docs, window):
    group = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    t = q.shape[-2]
    pos = torch.arange(t)
    lag = pos[:, None] - pos[None, :]
    keep = lag >= 0
    if window:
        keep = keep & (lag < window)
    if docs is not None:
        keep = keep & (docs[:, None, :, None] == docs[:, None, None, :])
    score = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    return (score.masked_fill(~keep, -torch.inf)).softmax(-1) @ v


@pytest.mark.parametrize('kv,t,d,window,documented', [(4, 131, 4, 37, True), (8, 7, 2, 23, False), (4, 1, 80, 512, True)])
def test_causal_gqa_values_and_shared_gradients(kv, t, d, window, documented):
    generator = torch.Generator().manual_seed(32)
    q, k, v = [torch.randn((2, heads, t, d), generator=generator, dtype=torch.float64, requires_grad=True)
               for heads in (16, kv, kv)]
    docs = ((torch.arange(t) + torch.arange(2)[:, None] * 3) // 5) if documented else None
    out = ops.attention(q, k, v, window=window, docs=docs)
    expected = _oracle_attention(q, k, v, docs, window)
    torch.testing.assert_close(out, expected, atol=3e-13, rtol=3e-13)
    upstream = torch.randn(out.shape, generator=generator, dtype=out.dtype)
    torch.testing.assert_close(_grads(out, (q, k, v), upstream), _grads(expected, (q, k, v), upstream), atol=3e-13, rtol=3e-13)


def test_causal_attention_rejects_nonintegral_grouping():
    with pytest.raises(ValueError, match='Hq divisible by Hkv'):
        ops.attention(torch.zeros(2, 5, 7, 4), torch.zeros(2, 2, 7, 4), torch.zeros(2, 2, 7, 4))


def _rms_ref(x, gain):
    return x / ((x * x).mean(-1, keepdim=True) + 1e-5).sqrt() * gain


def _rope_ref(x):
    dim = x.shape[-1]
    divisor = 10000. ** (torch.arange(dim // 2, dtype=x.dtype) * 2 / dim)
    angle = torch.arange(x.shape[1], dtype=x.dtype)[:, None] / divisor
    z = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())
    rotor = torch.polar(torch.ones_like(angle), angle)[:, None, :]
    return torch.view_as_real(z * rotor).flatten(-2)


@pytest.mark.parametrize('ffn', ['swiglu', 'gelu', 'relu2'])
@pytest.mark.parametrize('qk', [False, True])
def test_single_block_matches_bias_free_reference(ffn, qk):
    p = _preset(layers=1, ffn=ffn, qk=qk, kv_heads=2)
    model = Model(p, 'cpu')
    ids = torch.tensor([[1, 2, 17, 9, 2], [10, 2, 3, 2, 1]])
    h, _ = model.hidden(ids)
    actual = model.logits(h)
    w = {name: record.tensor for name, record in model.params.items()}
    x = w['embedding'][ids]
    s = _rms_ref(x, w['layers.0.attn_norm'])
    q, k, v = [(s @ w[f'layers.0.{role}'].T).unflatten(-1, (heads, p.head_dim))
               for role, heads in [('q', p.heads), ('k', p.n_kv), ('v', p.n_kv)]]
    if qk:
        q = _rms_ref(q, w['layers.0.q_norm'])
        k = _rms_ref(k, w['layers.0.k_norm'])
    q, k, v = _rope_ref(q).transpose(1, 2), _rope_ref(k).transpose(1, 2), v.transpose(1, 2)
    attended = _oracle_attention(q, k, v, None, 0).transpose(1, 2).reshape_as(x)
    y = x + attended @ w['layers.0.o'].T
    s = _rms_ref(y, w['layers.0.ffn_norm'])
    up = s @ w['layers.0.ffn_up'].T
    if ffn == 'swiglu':
        a = F.silu(s @ w['layers.0.ffn_gate'].T) * up
    elif ffn == 'gelu':
        a = F.gelu(up, approximate='none')
    else:
        a = up.relu().square()
    y = y + a @ w['layers.0.ffn_down'].T
    expected = _rms_ref(y, w['final_norm']) @ w['readout'].T
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    leaves = tuple(w.values())
    upstream = torch.randn(actual.shape, generator=torch.Generator().manual_seed(19))
    torch.testing.assert_close(_grads(actual, leaves, upstream), _grads(expected, leaves, upstream), atol=8e-6, rtol=6e-6)


def test_relu2_negative_zero_and_positive_derivative():
    x = torch.tensor([-3., -0.25, 0., 0.25, 3.], requires_grad=True)
    y = ops.relu2(x)
    torch.testing.assert_close(y, torch.tensor([0., 0., 0., 0.0625, 9.]))
    torch.testing.assert_close(_grads(y.sum(), (x,))[0], torch.tensor([0., 0., 0., 0.5, 6.]))


@pytest.mark.parametrize('cce', [False, True])
@pytest.mark.parametrize('cap', [0., 3.7])
def test_exact_ce_tails_softcap_and_mixed_targets(cce, cap):
    rng = torch.Generator().manual_seed(37)
    x = torch.randn(2, 5, 7, dtype=torch.float64, generator=rng).mul_(2).requires_grad_()
    w = torch.randn(13, 7, dtype=torch.float64, generator=rng).requires_grad_()
    targets = torch.tensor([[0, 7, 12, -1, 4], [5, 0, 9, -1, 12]], dtype=torch.int32)
    nll = ops.linear_nll(x, w, targets, cap=cap, scale=.6, cce=cce, token_tile=3, vocab_tile=4)
    raw = x @ w.T * .6
    logits = cap * (raw / cap).tanh() if cap else raw
    oracle = F.cross_entropy(logits.transpose(1, 2), targets.long(), reduction='none', ignore_index=-1)
    torch.testing.assert_close(nll, oracle, atol=2e-13, rtol=2e-13)
    upstream = torch.linspace(-.7, 1.3, targets.numel(), dtype=x.dtype).view_as(targets)
    torch.testing.assert_close(_grads(nll, (x, w), upstream), _grads(oracle, (x, w), upstream), atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize('cce', [False, True])
def test_ce_retains_log_vocab_for_huge_equal_logits(cce):
    x = torch.full((3, 1), 1e8)
    w = torch.ones(9, 1)
    nll = ops.linear_nll(x, w, torch.tensor([0, 3, 8]), cce=cce, token_tile=2, vocab_tile=4)
    torch.testing.assert_close(nll, torch.full((3,), math.log(9)))


def test_canon_filter_matches_serial_doc_aware_oracle_with_boundary_and_tail():
    rng = torch.Generator().manual_seed(102)
    x = torch.randn(2, 7, 3, generator=rng, dtype=torch.float64, requires_grad=True)
    k = torch.randn(4, 3, generator=rng, dtype=torch.float64, requires_grad=True)
    docs = torch.tensor([[4, 4, 4, 4, 6, 6, 6], [1, 2, 2, 2, 2, 2, 7]])
    for t, dilation in [(1, 1), (7, 1), (7, 2)]:
        y = ops.causal_conv(x[:, :t], k, docs[:, :t], dilation=dilation)
        ref = torch.stack([torch.stack([sum(k[lag] * x[b, j - lag * dilation]
                                            for lag in range(k.shape[0]) if j >= lag * dilation
                                            and docs[b, j] == docs[b, j - lag * dilation])
                                        for j in range(t)]) for b in range(x.shape[0])])
        upstream = torch.randn(y.shape, generator=rng, dtype=y.dtype)
        torch.testing.assert_close(y, ref)
        torch.testing.assert_close(_grads(y, (x, k), upstream), _grads(ref, (x, k), upstream))


def test_future_id_changes_neither_prefix_logits_nor_prefix_main_gradients():
    model = Model(_preset(local=3, doc=True, canon=4, v1=.1, qk=True, kv_heads=2), 'cpu')
    with torch.no_grad():
        model.blocks[0]['canon'][1:].fill_(.17)
    a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    b = torch.tensor([[1, 2, 3, 4, 13, 14, 15, 16]])
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2]])
    with torch.no_grad():
        a_h, _ = model.hidden(a, docs)
        b_h, _ = model.hidden(b, docs)
        torch.testing.assert_close(model.logits(a_h)[:, :4], model.logits(b_h)[:, :4])
        changed_past = a.clone()
        changed_past[:, :3] += 10
        hidden, _ = model.hidden(changed_past, docs)
        torch.testing.assert_close(hidden[:, 3:], a_h[:, 3:])
    a_nll, *_ = model.losses(a, docs, training=True)
    b_nll, *_ = model.losses(b, docs, training=True)
    leaves = tuple(record.tensor for record in model.params.values())
    torch.testing.assert_close(_grads(a_nll[:, :3].sum(), leaves), _grads(b_nll[:, :3].sum(), leaves))


def test_v1_first_value_receives_every_later_grouped_value_gradient():
    p = _preset(layers=4, v1=.1, kv_heads=2)
    model = Model(p, 'cpu')
    rng = torch.Generator().manual_seed(11)
    x = torch.randn(p.layers, 2, 1, p.width, generator=rng)
    _, first = model._attention(0, x[0], None, None, None)
    actual = 0
    expected = 0
    expected_first = _rms_ref(x[0], model.blocks[0]['attn_norm']) @ model.blocks[0]['v'].T
    upstream = torch.randn(2, 1, p.width, generator=rng)
    leaves = [model.blocks[0]['v']]
    for i, block in enumerate(model.blocks[1:], 1):
        y, _ = model._attention(i, x[i], None, first, None)
        actual = actual + (y * upstream).sum()
        raw = _rms_ref(x[i], block['attn_norm']) @ block['v'].T
        mix = model.v1_gates[i].sigmoid()
        v_mixed = (1 - mix) * raw + mix * expected_first
        v_grouped = v_mixed.unflatten(-1, (p.n_kv, p.head_dim)).repeat_interleave(p.heads // p.n_kv, dim=-2)
        expected = expected + ((v_grouped.flatten(-2) @ block['o'].T) * upstream).sum()
        leaves += [block['v'], model.v1_gates[i]]
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    expected_grads = _grads(expected, leaves)
    assert expected_grads[0].norm() > .1
    torch.testing.assert_close(_grads(actual, leaves), expected_grads, rtol=2e-6, atol=2e-6)


def test_skip_gates_have_identity_initial_function_and_recompute_keeps_boundaries():
    p = _preset(layers=5, v1=.5, kv_heads=2, value_embedding=True, x0=True, unet=True)
    eager = Model(p, 'cpu')
    no_skips = Model(replace(p, x0=False, unet=False), 'cpu')
    recompute = Model(replace(p, recompute=True, recompute_every=2), 'cpu')
    ids = torch.tensor([[1, 6, 9, 6, 3, 2], [6, 3, 4, 1, 7, 7]])

    def loss(model):
        return model.losses(ids, training=True)[0].sum()

    torch.testing.assert_close(loss(eager), loss(no_skips))
    for model in (eager, recompute):
        with torch.no_grad():
            model.blocks[0]['x0_b'].fill_(.21)
            model.unet_gates[3].fill_(.13)
            model.unet_gates[4].fill_(-.37)
    a, b = loss(eager), loss(recompute)
    torch.testing.assert_close(a, b)
    leaves_a = tuple(record.tensor for record in eager.params.values())
    leaves_b = tuple(record.tensor for record in recompute.params.values())
    torch.testing.assert_close(_grads(a, leaves_a), _grads(b, leaves_b))


def test_mtp_counts_only_in_document_t_plus_two_and_skips_validation_head():
    model = Model(_preset(mtp=.1, cap=1.2, cce=True), 'cpu')
    ids = torch.tensor([[14, 9, 3, 1, 5], [2, 0, 3, 6, 8]])
    docs = torch.tensor([[0, 0, 0, 1, 1], [2, 3, 3, 3, 3]])
    main, aux, count, router = model.losses(ids, docs, training=True)
    h, _ = model.hidden(ids[:, :-1])
    raw_main = model.logits(h)
    main_oracle = F.cross_entropy((1.2 * (raw_main / 1.2).tanh()).transpose(1, 2), ids[:, 1:], reduction='none')
    aux_logits = h[:, :-1] @ model.mtp_readout.T
    aux_oracle = F.cross_entropy(aux_logits[[0, 1, 1], [0, 1, 2]], ids[[0, 1, 1], [2, 3, 4]], reduction='sum')
    assert count == 3
    assert router.dtype == torch.float32 and router.item() == 0
    torch.testing.assert_close(main, main_oracle)
    torch.testing.assert_close(aux, aux_oracle)
    torch.testing.assert_close(_grads(aux, (model.mtp_readout,))[0], _grads(aux_oracle, (model.mtp_readout,))[0])
    with torch.no_grad():
        model.mtp_readout.fill_(torch.nan)
        eval_nll, eval_aux, eval_count, _ = model.losses(ids, docs, training=False)
    assert eval_aux.item() == 0 and eval_count == 0
    torch.testing.assert_close(eval_nll, main_oracle)


@pytest.mark.parametrize('steps', [2, 7])
def test_empty_mtp_is_graph_connected_without_using_readout(steps):
    model = Model(_preset(mtp=.2), 'cpu')
    ids = torch.arange(steps)[None]
    docs = torch.arange(steps)[None]
    with torch.no_grad():
        model.mtp_readout.fill_(torch.nan)
    _, aux, count, _ = model.losses(ids, docs, training=True)
    assert count == 0 and aux.item() == 0
    embedding_grad, head_grad = torch.autograd.grad(aux, (model.embedding, model.mtp_readout), allow_unused=True)
    assert torch.count_nonzero(embedding_grad) == 0
    assert head_grad is None


def test_initialization_is_seeded_untied_and_ablation_changes_only_intended_leaves():
    p = _preset(layers=1)
    base = Model(p, 'cpu', seed=7)
    duplicate = Model(p, 'cpu', seed=7)
    other_seed = Model(p, 'cpu', seed=8)
    assert not torch.equal(base.embedding, other_seed.embedding)
    assert base.embedding is not base.readout
    assert base.embedding.abs().max() <= 3
    for name, record in base.params.items():
        torch.testing.assert_close(record.tensor, duplicate.params[name].tensor, atol=0, rtol=0)
        assert record.tensor.is_leaf and record.tensor.is_contiguous() and record.tensor.dtype == torch.float32
    for mode in ('zero_residual', 'small_residual', 'zero_head'):
        candidate = Model(replace(p, init=mode), 'cpu', seed=7)
        for name, record in base.params.items():
            resid = name.endswith(('.o', '.ffn_down'))
            scale = 0 if (mode == 'zero_residual' and resid) or (mode == 'zero_head' and name == 'readout') else (
                .01 if mode == 'small_residual' and resid else 1)
            torch.testing.assert_close(candidate.params[name].tensor, scale * record.tensor)
        if mode == 'zero_head':
            nll, *_ = candidate.losses(torch.tensor([[1, 2, 3, 7]]), training=True)
            grads = _grads(nll.sum(), tuple(rec.tensor for rec in candidate.params.values()))
            assert grads[-1].norm() > .1
            assert all(torch.count_nonzero(grad) == 0 for grad in grads[:-1])


def test_meta_registry_counts_official_sizes_and_parametrization_scales():
    for name, count in [('d329', 373867520), ('xl', 1577115200), ('2p7b', 2680588800)]:
        model = Model(PRESETS[name], 'meta')
        assert sum(record.tensor.numel() for record in model.params.values()) == count
    p = replace(PRESETS['d329'], layers=48, mup=True, completep=True)
    model = Model(p, 'meta')
    for name in ('embedding', 'readout', 'final_norm'):
        assert model.params[name].lr_scale == 1
        assert model.params[name].eps_scale == .5
    assert model.params['layers.0.q'].lr_scale == .5
    assert model.params['layers.0.q'].eps_scale == .25
    assert model.params['layers.0.q'].decay_scale == 2
    assert model.params['layers.0.attn_norm'].eps_scale == .25
    assert model.params['layers.0.attn_norm'].decay_scale == 0
    assert model.residual_scale == model.readout_scale == .5


def test_shape_contract_rejects_missing_docs_wrong_axes_or_too_long():
    model = Model(_preset(doc=True), 'cpu')
    with pytest.raises(ValueError, match='requires document IDs'):
        model.hidden(torch.zeros(1, 3, dtype=torch.long))
    with pytest.raises(ValueError, match='matching token IDs'):
        model.losses(torch.zeros(1, 5, dtype=torch.long), torch.zeros(1, 4, dtype=torch.long), training=True)
    with pytest.raises(ValueError, match='expected token IDs'):
        model.hidden(torch.zeros(2, 10, dtype=torch.long))
    with pytest.raises(ValueError, match='linear CE expects'):
        ops.linear_nll(torch.zeros(2, 3, 4), torch.zeros(7, 4), torch.zeros(3, 2, dtype=torch.long))


@pytest.mark.parametrize('last', [-1, 19])
def test_main_target_cannot_be_ignored_or_outside_vocabulary(last):
    model = Model(_preset(), 'cpu')
    ids = torch.tensor([[1, 2, last]])
    with pytest.raises(ValueError):
        model.losses(ids, training=True)
    with pytest.raises(ValueError):
        model.hidden(ids)


def test_mtp_requires_three_tokens_in_the_same_continuous_run():
    model = Model(_preset(mtp_head=True), 'cpu')
    ids = torch.tensor([[1, 2, 3]])
    docs = torch.tensor([[0, 1, 0]])
    with torch.no_grad():
        model.mtp_readout.fill_(torch.nan)
    _, aux, count, _ = model.losses(ids, docs, training=True)
    assert count == 0 and aux.item() == 0


def test_ngpt_gain_scales_logits_and_uses_same_projection_for_training():
    p = _preset(layers=1, variant='ngpt', cap=2.)
    model = Model(p, 'cpu')
    ids = torch.tensor([[2, 3, 5, 7]])
    h, _ = model.hidden(ids[:, :-1])
    raw = h @ model.readout.T
    torch.testing.assert_close(model.logits(h), raw)
    with torch.no_grad():
        model.readout_gain.add_(.03)
    logits = model.logits(h)
    torch.testing.assert_close(logits, raw * (1. + .03 * math.sqrt(p.width)))
    gain_grad, = torch.autograd.grad(logits.sum(), model.readout_gain)
    torch.testing.assert_close(gain_grad, raw.sum((0, 1)) * math.sqrt(p.width))
    nll = model.losses(ids, training=True)[0]
    target = F.cross_entropy((p.cap * (logits / p.cap).tanh()).transpose(1, 2), ids[:, 1:], reduction='none')
    torch.testing.assert_close(nll, target)
    with pytest.raises(ValueError, match='materialized CE'):
        replace(p, cce=True)


def test_looped_moe_effective_attention_and_gates_match_expanded_gradients(monkeypatch):
    p = _preset(variant='looped_moe', local=3, v1=.1, unet=True)
    looped, unrolled = Model(p, 'cpu'), Model(replace(p, variant='moe'), 'cpu')
    with torch.no_grad():
        looped.unet_gates[2].fill_(.17)
        looped.unet_gates[3].fill_(-.24)
        for name, record in unrolled.params.items():
            source = name
            if name.startswith('layers.') and not name.endswith(('.v1_logit', '.unet_alpha')):
                _, layer, param = name.split('.', 2)
                source = f'layers.{int(layer) % 2}.{param}'
            record.tensor.copy_(looped.params[source].tensor)
    windows = []
    attention = ops.attention

    def record_window(q, k, v, **options):
        windows.append(options['window'])
        return attention(q, k, v, **options)

    monkeypatch.setattr(ops, 'attention', record_window)
    ids = torch.tensor([[2, 3, 5, 7, 10, 7, 2]])
    a, _, _, router_a = looped.losses(ids, training=True)
    b, _, _, router_b = unrolled.losses(ids, training=True)
    assert windows == [3, 3, 3, 0] * 2
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(router_a, router_b)
    ag, = torch.autograd.grad(a.sum() + router_a, looped.blocks[0]['q'])
    b0, b2 = torch.autograd.grad(b.sum() + router_b, (unrolled.blocks[0]['q'], unrolled.blocks[2]['q']))
    torch.testing.assert_close(ag, b0 + b2, rtol=3e-5, atol=3e-6)
