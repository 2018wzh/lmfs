from dataclasses import replace

import pytest
import torch

from a3.presets import get_recipe
from a3.train.model import Model
from a3.train.optim import Optimizer


def _sample():
    return torch.tensor([[1, 3, 8, 9, 6, 4, 5, 2, 7], [2, 7, 1, 8, 3, 9, 5, 5, 6]])


@pytest.mark.parametrize('name', ('cola', 'attnres_full', 'attnres_block', 'moe', 'looped_moe', 'ngpt',
                                  'engram', 'peer', 'selective_ssm', 'deltanet'))
def test_research_main_logits_do_not_read_future(name):
    p = replace(get_recipe(name, tiny=True), doc=True)
    model = Model(p, 'cpu')
    tokens = _sample()
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 2], [0, 0, 0, 0, 1, 1, 1, 1, 1]])
    other = tokens.clone()
    other[:, 5:] += 12
    a = model.logits(model.hidden(tokens, docs)[0])[:, :5]
    b = model.logits(model.hidden(other, docs)[0])[:, :5]
    torch.testing.assert_close(a, b, atol=1e-6, rtol=2e-6)
    (ga,) = torch.autograd.grad(a.square().sum(), (model.embedding,))
    (gb,) = torch.autograd.grad(b.square().sum(), (model.embedding,))
    torch.testing.assert_close(ga, gb, atol=3e-5, rtol=1e-5)


def test_looped_moe_gradients_are_the_sum_of_untied_layers():
    p = get_recipe('looped_moe', tiny=True)
    tied = Model(p, 'cpu')
    untied = Model(replace(p, variant='moe'), 'cpu')
    mapping = {name: name for name in untied.params}
    for name in mapping:
        if name.startswith('layers.'):
            _, idx, suffix = name.split('.', 2)
            mapping[name] = f'layers.{int(idx) % (p.layers // 2)}.{suffix}'
    with torch.no_grad():
        for name, record in untied.params.items():
            record.tensor.copy_(tied.params[mapping[name]].tensor)
    reports = []
    for model in (tied, untied):
        main, _, _, aux = model.losses(_sample(), training=True)
        (main.sum() + aux * main.numel()).backward()
        reports.append((main, aux))
    torch.testing.assert_close(reports[0][0], reports[1][0], atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(reports[0][1], reports[1][1], atol=2e-6, rtol=1e-6)
    total = {name: torch.zeros_like(record.tensor) for name, record in tied.params.items()}
    for name, record in untied.params.items():
        if record.tensor.grad is not None:
            total[mapping[name]].add_(record.tensor.grad)
    for name, record in tied.params.items():
        got = record.tensor.grad if record.tensor.grad is not None else torch.zeros_like(record.tensor)
        torch.testing.assert_close(got, total[name], atol=3e-5, rtol=2e-5, msg=name)


def test_full_and_block1_depth_mix_match_after_gradients():
    p = get_recipe('attnres_full', tiny=True)
    models = (Model(p, 'cpu'), Model(replace(p, variant='attnres_block', attnres_block=1), 'cpu'))
    grads, logits = [], []
    for model in models:
        with torch.no_grad():
            for name, record in model.params.items():
                if 'query' in name:
                    record.tensor.copy_(torch.linspace(-1, 1, p.width))
        y = model.logits(model.hidden(_sample())[0])
        y.square().mean().backward()
        logits.append(y)
        grads.append({k: rec.tensor.grad for k, rec in model.params.items()})
    torch.testing.assert_close(*logits, atol=1e-6, rtol=1e-6)
    for name in grads[0]:
        torch.testing.assert_close(grads[0][name], grads[1][name], atol=1e-6, rtol=1e-6, msg=name)


def test_ngpt_keeps_non_square_master_axes_projected_after_optimizer():
    p = get_recipe('ngpt', tiny=True)
    model = Model(p, 'cpu')
    checks = {'embedding': -1, 'readout': -1, 'layers.0.ffn_up': -1, 'layers.0.ffn_down': 0}
    for after in (False, True):
        if after:
            main, _, _, _ = model.losses(_sample(), training=True)
            main.mean().backward()
            opt = Optimizer(model.params, p)
            opt.step({k: rec.tensor.grad for k, rec in model.params.items()}, .001, torch.tensor(.5))
        for name, dim in checks.items():
            w = model.params[name].tensor
            norms = torch.linalg.vector_norm(w, dim=dim)
            torch.testing.assert_close(norms, torch.ones_like(norms), atol=5e-7, rtol=5e-7)
        hidden = model.hidden(_sample())[0]
        torch.testing.assert_close(torch.linalg.vector_norm(hidden, dim=-1), torch.ones(hidden.shape[:-1]))
