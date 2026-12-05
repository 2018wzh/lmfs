import math
import os

import pytest
import torch

from a3.presets import get_preset
from a3.segments import continuous_segments
from a3.research.recurrent import RecurrentBlock, delta_scan, selective_scan
from a3.train.model import Model


_DEVICES = (
    'cpu',
    pytest.param('cuda', marks=pytest.mark.skipif(
        os.environ.get('A3_GPU_TESTS') != '1', reason='requires explicitly allocated A100 devices')),
)


def _device(name):
    if name == 'cuda' and (torch.cuda.device_count() != 2 or
                           any(torch.cuda.get_device_capability(i) != (8, 0) for i in range(2))):
        pytest.fail('Requires exactly two allocated SM80 devices')
    return torch.device(name, 0) if name == 'cuda' else torch.device(name)


def _draw(shape, gen):
    return torch.randn(shape, generator=gen, dtype=torch.float64)


def _seq_docs(t):
    ix = torch.arange(t)
    left = (ix >= 31).long() - (ix >= 37).long() + (ix >= 67).long()
    right = (ix >= 5).long() + (ix >= 65).long()
    return torch.stack((left, right))


def _serial_ssm(x, b, c, dt, a, docs):
    state = x.new_zeros((len(x), *a.shape))
    out = []
    for i in range(x.shape[1]):
        if docs is not None and i:
            state = torch.where((docs[:, i] != docs[:, i-1])[:, None, None, None], 0., state)
        step = dt[:, i].unsqueeze(-1)
        z = step * a
        norm = torch.where(a.abs() < 1e-7, torch.ones_like(a), a)
        # Simpson's quadrature on [0, dt] is indistinguishable from exact here,
        # including the derivative at A=0, without dividing two tiny numbers.
        integral = torch.where(a.abs() < 1e-7, step * (1 + 4 * (z / 2).exp() + z.exp()) / 6,
                               z.expm1() / norm)
        state = state * z.exp() + x[:, i].unsqueeze(-1) * b[:, i].unsqueeze(-2) * integral
        out.append(torch.einsum('bhds,bhs->bhd', state, c[:, i]))
    return torch.stack(out, 1), state


def _serial_delta(q, k, v, beta, docs):
    # Store values as rows here, opposite to the primitive's returned layout.
    s = q.new_zeros((q.shape[0], q.shape[2], v.shape[-1], q.shape[-1]))
    out = []
    for j, (qj, kj, vj, bj) in enumerate(zip(q.unbind(1), k.unbind(1), v.unbind(1), beta.unbind(1), strict=True)):
        if docs is not None and j:
            s = torch.where((docs[:, j] != docs[:, j-1])[:, None, None, None], 0., s)
        error = vj - (s * kj.unsqueeze(-2)).sum(-1)
        s = s + torch.einsum('bhv,bhk->bhvk', bj.unsqueeze(-1) * error, kj)
        out.append((s * qj.unsqueeze(-2)).sum(-1))
    return torch.stack(out, 1), s.transpose(-1, -2)


def _compare_vjp(got, want, inputs, refs, gen, atol, rtol):
    cotangent = tuple(_draw(y.shape, gen) for y in want)
    for actual, expected in zip(got, want, strict=True):
        torch.testing.assert_close(actual, expected.to(actual), atol=atol, rtol=rtol)
    dg = torch.autograd.grad(got, inputs, tuple(g.to(y) for g, y in zip(cotangent, got, strict=True)))
    dw = torch.autograd.grad(want, refs, cotangent)
    for actual, expected in zip(dg, dw, strict=True):
        torch.testing.assert_close(actual, expected.to(actual), atol=atol, rtol=rtol)


@pytest.mark.parametrize('device', _DEVICES)
def test_selective_ssm_pulse_zoh_and_document_reset(device):
    device = _device(device)
    x = torch.tensor([1., 0., 0., 0.], device=device).reshape(1, 4, 1, 1)
    one = torch.ones_like(x)
    dt = one * math.log(2)
    a = torch.full((1, 1, 1), -1., device=device)
    y, last = selective_scan(x, one, one, dt, a)
    torch.testing.assert_close(y.flatten(), x.new_tensor([0.5, 0.25, 0.125, 0.0625]))
    torch.testing.assert_close(last.flatten(), x.new_tensor([0.0625]))
    docs = torch.tensor([[1, 1, 2, 1]], device=device)
    y, last = selective_scan(x, one, one, dt, a, docs)
    torch.testing.assert_close(y.flatten(), x.new_tensor([0.5, 0.25, 0., 0.]))
    torch.testing.assert_close(last, torch.zeros_like(last))


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('rewrite,expected', [(1., 5.), (0.5, 3.5)])
def test_delta_overwrites_one_key_without_changing_orthogonal_key(device, rewrite, expected):
    device = _device(device)
    keys = torch.tensor([[1., 0.], [0., 1.], [1., 0.]], device=device).reshape(1, 3, 1, 2)
    v = keys.new_tensor([2., 7., 5.]).reshape(1, 3, 1, 1)
    beta = keys.new_tensor([1., 1., rewrite]).reshape(1, 3, 1)
    y, last = delta_scan(keys, keys, v, beta)
    torch.testing.assert_close(y.flatten(), keys.new_tensor([2., 7., expected]))
    torch.testing.assert_close(last.flatten(), keys.new_tensor([expected, 7.]))


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('variant', ('selective', 'delta'))
def test_empty_scan_returns_zero_state_and_vjp(device, variant):
    device = _device(device)
    docs = torch.empty((2, 0), dtype=torch.int32, device=device)
    token = torch.empty((2, 0, 3, 4), device=device)
    value = torch.empty((2, 0, 3, 5), device=device)
    if variant == 'selective':
        scan = selective_scan
        args = token, value, value, token, torch.ones((3, 4, 5), device=device)
        output_shape = token.shape
    else:
        scan = delta_scan
        args = token, token, value, token[..., 0]
        output_shape = value.shape
    inputs = tuple(x.detach().requires_grad_() for x in args)
    y, last = scan(*inputs, docs)
    assert y.shape == output_shape
    torch.testing.assert_close(last, token.new_zeros((2, 3, 4, 5)))
    for grad, x in zip(torch.autograd.grad(y.sum() + last.sum(), inputs), inputs, strict=True):
        torch.testing.assert_close(grad, torch.zeros_like(x))


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('variant,boundary', [('selective', 4), ('selective', 64), ('delta', 4), ('delta', 32)])
def test_forward_and_vjp_isolate_an_overflowing_document(device, variant, boundary):
    device = _device(device)
    docs = torch.full((1, boundary + 1), 8, dtype=torch.long, device=device)
    docs[:, 0] = docs[:, -1] = 7
    one = torch.ones((1, boundary + 1, 1, 1), device=device)
    limit = torch.finfo(one.dtype).max
    if variant == 'selective':
        scan, oracle = selective_scan, _serial_ssm
        x, b = one.clone(), one.clone()
        x[:, boundary-1], b[:, boundary-1] = limit, 2.
        args = x, b, one, one, torch.zeros((1, 1, 1), device=device)
        shared = 4
    else:
        scan, oracle = delta_scan, _serial_delta
        v = one.clone()
        v[:, boundary-2], v[:, boundary-1] = -limit, limit
        args = one, one, v, one.squeeze(-1)
        shared = len(args)
    inputs = tuple(x.detach().requires_grad_() for x in args)
    refs = tuple((x if i == shared else x[:, -1:]).detach().double().requires_grad_()
                 for i, x in enumerate(args))
    y, last = scan(*inputs, docs)
    assert torch.isinf(y[0, boundary-1, 0, 0])
    torch.testing.assert_close(y[:, -1:], torch.ones_like(y[:, -1:]))
    torch.testing.assert_close(last, torch.ones_like(last))
    expected_y, expected_last = oracle(*refs, None)
    grads = torch.autograd.grad(y[:, -1:].sum() + last.sum(), inputs)
    ref_grads = torch.autograd.grad(expected_y.sum() + expected_last.sum(), refs)
    for i, (grad, ref_grad) in enumerate(zip(grads, ref_grads, strict=True)):
        if i != shared:
            torch.testing.assert_close(grad[:, :-1], torch.zeros_like(grad[:, :-1]))
            grad = grad[:, -1:]
        torch.testing.assert_close(grad, ref_grad.to(grad))


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('steps', [1, 64, 69])
def test_selective_reads_final_state_and_vjp_against_serial_fp64(device, steps):
    device = _device(device)
    gen = torch.Generator().manual_seed(728)
    n, d, h, b = 16, 7, 2, 2
    a = -_draw((h, d, n), gen).abs() - 0.1
    a[0, 0, 0] = 0.
    a[1, 2, 3] = -1e-8
    shape = (b, steps, h, d)
    bases = (b, steps, h, n)
    data = (_draw(shape, gen), _draw(bases, gen), _draw(bases, gen), _draw(shape, gen).sigmoid(), a)
    refs = tuple(x.requires_grad_() for x in data)
    inputs = tuple(x.detach().to(device, torch.float32).requires_grad_() for x in data)
    docs = None if steps == 1 else _seq_docs(steps)
    presegmented = steps == 69
    given = continuous_segments(docs) if presegmented else docs
    actual = selective_scan(*inputs, None if given is None else given.to(device), presegmented=presegmented)
    expected = _serial_ssm(*refs, docs)
    _compare_vjp(actual, expected, inputs, refs, gen, atol=1e-4, rtol=3e-5)


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('steps', [1, 32, 69])
def test_delta_reads_block_end_and_vjp_against_serial_fp64(device, steps):
    device = _device(device)
    gen = torch.Generator().manual_seed(714)
    h, b, d, dv = 2, 2, 7, 17
    shape = (b, steps, h, d)
    q, k = (_draw(shape, gen) for _ in range(2))
    q, k = (x / x.norm(p=2, dim=-1, keepdim=True) for x in (q, k))
    data = (q, k, _draw((b, steps, h, dv), gen), _draw((b, steps, h), gen).sigmoid())
    refs = tuple(x.requires_grad_() for x in data)
    inputs = tuple(x.detach().to(device, torch.float32).requires_grad_() for x in data)
    docs = None if steps == 1 else _seq_docs(steps)
    presegmented = steps == 69
    given = continuous_segments(docs) if presegmented else docs
    actual = delta_scan(*inputs, None if given is None else given.to(device), presegmented=presegmented)
    expected = _serial_delta(*refs, docs)
    _compare_vjp(actual, expected, inputs, refs, gen, atol=4e-5, rtol=3e-5)


def _reference_branch(x, weights, heads, docs, variant):
    b, t, d = x.shape
    hshape = (b, t, heads, d // heads)
    if variant == 'selective_ssm':
        pre = x @ weights['ssm_in'].T
        w = weights['ssm_conv']
        conv = []
        for i in range(t):
            value = pre[:, i] * w[:, 0]
            for lag in range(1, min(i + 1, 4)):
                keep = (docs[:, i-lag:i] == docs[:, i:i+1]).all(1)
                value = value + torch.where(keep[:, None], pre[:, i-lag] * w[:, lag], 0.)
            conv.append(value)
        u = torch.nn.functional.silu(torch.stack(conv, 1))
        mix, read = ((u @ weights[f'ssm_{key}'].T).unflatten(-1, (heads, -1)) for key in ('b', 'c'))
        dt = torch.nn.functional.softplus((u @ weights['ssm_dt'].T).reshape(hshape) + weights['ssm_dt_bias'])
        read, _ = _serial_ssm(u.reshape(hshape), mix, read, dt, -weights['ssm_log_a'].exp(), docs)
        y = read.reshape_as(x) * torch.nn.functional.silu(x @ weights['ssm_gate'].T)
    else:
        q, k = (torch.nn.functional.normalize(torch.nn.functional.silu(x @ weights[f'delta_{key}'].T).reshape(hshape), dim=-1)
                for key in ('q', 'k'))
        value = (x @ weights['delta_v'].T).reshape(hshape)
        beta = (x @ weights['delta_beta'].T).sigmoid()
        reads, _ = _serial_delta(q, k, value, beta, docs)
        y = reads.reshape_as(x)
    return y @ weights['recurrent_out'].T


@pytest.mark.parametrize('variant', ('selective_ssm', 'deltanet'))
def test_recurrent_block_tiny_matches_all_fp64_weight_and_input_gradients(variant):
    p = get_preset('d329', tiny=True)
    model = Model(p, 'cpu')
    block = RecurrentBlock(model, 'r', variant)
    gen = torch.Generator().manual_seed(36)
    x = _draw((2, p.seq, p.width), gen)
    docs = torch.tensor([[0, 0, 0, 1, 0, 0, 0, 0, 0], [9, 9, 10, 10, 10, 11, 11, 12, 12]])
    vals = {record.name.removeprefix('r.'): record.tensor for record in model.params.values() if record.name.startswith('r.')}
    weights = {k: v.detach().double().requires_grad_() for k, v in vals.items()}
    inputs = (x.float().requires_grad_(), *vals.values())
    refs = (x.requires_grad_(), *weights.values())
    got = block(inputs[0], continuous_segments(docs), presegmented=True)
    want = _reference_branch(refs[0], weights, p.heads, docs, variant)
    _compare_vjp((got,), (want,), inputs, refs, gen, atol=8e-6, rtol=5e-5)
    # Reusing label 0 after 1 must not reconnect either convolution or recurrent state.
    later = block(inputs[0], docs)[0, 4:].square().sum()
    dx, = torch.autograd.grad(later, inputs[:1])
    torch.testing.assert_close(dx[0, :4], torch.zeros_like(dx[0, :4]), atol=0., rtol=0.)
