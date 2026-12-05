import math
import os

import pytest
import torch
import torch.nn.functional as F

from a3.train import ops


_A100 = pytest.mark.skipif(os.environ.get('A3_GPU_TESTS') != '1', reason='requires an allocated A100')
_DEVICES = ('cpu', pytest.param('cuda', marks=_A100))


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('cce', [False, True])
@pytest.mark.parametrize('invalid', [-2, 2])
def test_ce_rejects_out_of_range_last_target(device, cce, invalid):
    x = torch.zeros(3, 1, device=device)
    w = torch.zeros(2, 1, device=device)
    with pytest.raises(ValueError, match='class IDs'):
        ops.linear_nll(x, w, torch.tensor([0, -1, invalid], device=device), cce=cce)


@pytest.mark.parametrize('cce', [False, True])
def test_ce_rejects_negative_softcap(cce):
    with pytest.raises(ValueError, match='softcap'):
        ops.linear_nll(torch.zeros(1, 1), torch.zeros(2, 1), torch.zeros(1, dtype=torch.int64), cce=cce, cap=-1.)


@pytest.mark.parametrize('device', _DEVICES)
def test_logits_nll_handles_fp32_scaling_and_exact_ignore_gradient(device):
    raw = torch.tensor([[.5, 1., -.5], [1., 2., 3.], [3., .5, 4.]], device=device).T.requires_grad_()
    target = torch.tensor([1, -1, 2], device=device)
    dy = torch.tensor([-.25, 3., 1.5], device=device)
    actual = ops.nll_from_logits(raw, target, scale=.6, cap=1.2)
    ref = F.cross_entropy(1.2 * (raw * .5).tanh(), target, ignore_index=-1, reduction='none')
    torch.testing.assert_close(actual, ref)
    (draw,) = torch.autograd.grad(actual, raw, dy)
    (expected,) = torch.autograd.grad(ref, raw, dy)
    torch.testing.assert_close(draw, expected)
    torch.testing.assert_close(draw[1], torch.zeros_like(draw[1]), atol=0, rtol=0)


def test_cpu_bf16_cce_accumulates_both_gradients_before_rounding():
    x = torch.tensor([[0., 1024.], [0., 1.], [0., -1024.]], dtype=torch.bfloat16, requires_grad=True)
    w = torch.tensor([[1024., 0.], [1., 0.], [-1024., 0.], [0., 0.]], dtype=torch.bfloat16, requires_grad=True)
    target = torch.tensor([3, 3, 3])
    streamed = ops.linear_nll(x, w, target, cce=True, token_tile=1, vocab_tile=1)
    materialized = ops.linear_nll(x, w, target)
    torch.testing.assert_close(streamed, materialized, rtol=0, atol=0)
    dx, dw = torch.autograd.grad(streamed.sum(), (x, w))
    ref_dx, ref_dw = torch.autograd.grad(materialized.sum(), (x, w))
    torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
    torch.testing.assert_close(dw, ref_dw, rtol=0, atol=0)
    torch.testing.assert_close(dx.float(), torch.tensor([[.25, 0.]]).expand(3, 2))
    torch.testing.assert_close(dw[:, 1].float(), torch.tensor([.25, .25, .25, -.75]))


@pytest.mark.parametrize('device', _DEVICES)
def test_strided_rms_gain_and_input_vjps(device):
    rng = torch.Generator().manual_seed(179)
    x = torch.randn(2, 5, 3, 7, generator=rng).to(device).requires_grad_()
    gain = torch.randn(3, 14, generator=rng).to(device)[:, ::2].requires_grad_()
    dy = torch.randn(x.shape, generator=rng).to(device)
    actual = ops.rms_norm(x, gain)
    ref = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * gain
    torch.testing.assert_close(actual, ref, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, gain), dy),
                               torch.autograd.grad(ref, (x, gain), dy), atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('device', _DEVICES)
def test_strided_rope_tables_and_input_vjp(device):
    rng = torch.Generator().manual_seed(813)
    x = torch.randn(2, 5, 3, 8, generator=rng).to(device).requires_grad_()
    dy = torch.randn(x.shape, generator=rng).to(device)
    angles = torch.randn(5, 8, generator=rng).to(device)
    cos, sin = angles.cos()[:, ::2], angles.sin()[:, ::2]
    actual = ops.rope(x, cos, sin)
    pairs = x.reshape(2, 5, 3, 4, 2)
    rotation = torch.stack((cos, -sin, sin, cos), dim=-1).reshape(5, 4, 2, 2)
    ref = torch.einsum('btqfi,tfoi->btqfo', pairs, rotation).reshape_as(x)
    torch.testing.assert_close(actual, ref, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(torch.autograd.grad(actual, x, dy), torch.autograd.grad(ref, x, dy),
                               atol=2e-6, rtol=2e-5)


def test_swiglu_rejects_broadcasting_mixed_dtypes_and_devices():
    gate = torch.ones(2, 3)
    for value in (torch.ones(1, 3), torch.ones(2, 3, dtype=torch.float64), torch.ones(2, 3, device='meta')):
        with pytest.raises(ValueError, match='share shape, dtype, and device'):
            ops.swiglu(gate, value)


@pytest.mark.parametrize('device', _DEVICES)
@pytest.mark.parametrize('presegmented', [False, True])
def test_attention_does_not_connect_repeated_document_ids(device, presegmented):
    docs = torch.tensor([[0, 1, 1, 2]] if presegmented else [[7, 8, 8, 7]], device=device)
    q = torch.zeros(1, 2, 4, 2, device=device, dtype=torch.bfloat16)
    k = torch.zeros_like(q[:, :1])
    v = torch.tensor([[[[4., 2.], [2., 6.], [8., 4.], [3., 10.]]]], device=device, dtype=q.dtype).requires_grad_()
    got = ops.attention(q, k, v, docs=docs, presegmented=presegmented)
    want = torch.tensor([[[[4., 2.], [2., 6.], [5., 5.], [3., 10.]]]]).expand(1, 2, 4, 2)
    torch.testing.assert_close(got.float().cpu(), want, atol=0, rtol=0)
    (dv,) = torch.autograd.grad(got[:, :, -1].sum(), v)
    torch.testing.assert_close(dv.float().cpu(), torch.tensor([[[[0., 0.], [0., 0.], [0., 0.], [2., 2.]]]]), atol=0, rtol=0)


def test_dilated_convolution_does_not_jump_across_document_boundaries():
    docs = torch.tensor([[7, 8, 8, 7]])
    x = torch.tensor([[[2.], [3.], [5.], [11.]]], requires_grad=True)
    w = torch.tensor([[2.], [4.]], requires_grad=True)
    got = ops.causal_conv(x, w, docs, dilation=3)
    torch.testing.assert_close(got, torch.tensor([[[4.], [6.], [10.], [22.]]]))
    dx, dw = torch.autograd.grad(got[:, -1].sum(), (x, w))
    torch.testing.assert_close(dx, torch.tensor([[[0.], [0.], [0.], [2.]]]))
    torch.testing.assert_close(dw, torch.tensor([[11.], [0.]]))


@_A100
@pytest.mark.parametrize('cap', [0., 1.75])
def test_cuda_tiled_ce_tail_ignored_rows_and_vjp(cap):
    assert torch.cuda.get_device_capability() == (8, 0)
    rng = torch.Generator().manual_seed(528)
    x_cpu = torch.randint(-7, 8, (69, 70), generator=rng).float()[:, ::2] / 8
    w_cpu = torch.randint(-7, 8, (35, 131), generator=rng).float().T / 8
    target = torch.randint(0, 131, (69,), generator=rng)
    target[::4] = -1
    target[-1] = 130
    dy = torch.randn(69, generator=rng)
    raw = (x_cpu @ w_cpu.T).bfloat16().float().requires_grad_()
    z = raw * .6
    if cap:
        z = cap * (z / cap).tanh()
    want_nll = F.cross_entropy(z, target, ignore_index=-1, reduction='none')
    (dz,) = torch.autograd.grad(want_nll, raw, dy)
    dz = dz.bfloat16().float()
    want_dx = (dz @ w_cpu).bfloat16().float()
    want_dw = dz.T @ x_cpu
    x = torch.stack((x_cpu, torch.zeros_like(x_cpu)), dim=-1).flatten(1).cuda()[:, ::2].requires_grad_()
    w = w_cpu.T.contiguous().cuda().T.requires_grad_()
    actual = ops.linear_nll(x, w, target.cuda(), cce=True, token_tile=35, vocab_tile=65, cap=cap, scale=.6)
    dx, dw = torch.autograd.grad(actual, (x, w), dy.cuda())
    torch.testing.assert_close(actual.cpu(), want_nll, atol=1e-5, rtol=2e-6)
    torch.testing.assert_close(dx.cpu(), want_dx, atol=.005, rtol=.016)
    torch.testing.assert_close(dw.cpu(), want_dw, atol=.005, rtol=.016)
    torch.testing.assert_close(dx.cpu()[target == -1], torch.zeros_like(want_dx[target == -1]), atol=0, rtol=0)


@_A100
def test_cuda_tiled_ce_preserves_log_vocab_for_huge_equal_logits():
    assert torch.cuda.get_device_capability() == (8, 0)
    x = torch.full((3, 1), 1e8, device='cuda')
    w = torch.ones(65, 1, device='cuda')
    target = torch.tensor([0, -1, 64], device='cuda')
    loss = ops.linear_nll(x, w, target, cce=True)
    torch.testing.assert_close(loss.cpu(), torch.tensor([math.log(65), 0., math.log(65)]))
