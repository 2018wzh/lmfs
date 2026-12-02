import os

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get('A3_GPU_TESTS') != '1', reason='requires explicitly allocated A100 devices')


def _device():
    if torch.cuda.device_count() != 2 or any(torch.cuda.get_device_capability(i) != (8, 0) for i in range(2)):
        pytest.fail('Requires exactly two allocated SM80 devices')
    return torch.device('cuda', 0)


@pytest.mark.parametrize('policy,atol,rtol', [
    ('ieee', 3e-5, 1e-5), ('tf32x3', 4e-5, 2e-5), ('fp16_acc32', 8e-3, 3e-3),
    ('fp16_compensated', 5e-5, 3e-5), ('tf32x3_ieee_dw', 4e-5, 2e-5),
])
def test_gemm_strides_scales_epilogue_and_graph(policy, atol, rtol):
    import torch.nn.functional as F

    from a3.parallel.kernels import CUDAOps

    device = _device()
    gen = torch.Generator(device=device).manual_seed(314)
    a = torch.randn((35, 9), device=device, generator=gen).T
    b = torch.randn((17, 70), device=device, generator=gen)[:, ::2].T
    expected = (a.double() @ b.double()).float()
    ops = CUDAOps(policy, gelu_epilogue=True, dgelu_layout=True, graph=True)
    for role in ('forward', 'dx', 'dw'):
        torch.testing.assert_close(ops.mm(a, b, role), expected, atol=atol, rtol=rtol)
    dst = torch.full_like(expected, 1)
    ops.addmm(dst, a, b, 'dw')
    torch.testing.assert_close(dst, expected + 1, atol=atol, rtol=rtol)
    for x, z_ref in ((a, expected), (a * 0, expected * 0), (-a, -expected)):
        z, y = ops.linear_gelu(x, b)
        torch.testing.assert_close(z, z_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(y, F.gelu(z_ref), atol=atol, rtol=rtol)
        z_ref = z_ref.detach().requires_grad_()
        grad, = torch.autograd.grad(F.gelu(z_ref).sum(), z_ref)
        g, gt = ops.gelu_backward_pair(z, torch.ones_like(z))
        torch.testing.assert_close(g, grad, atol=atol, rtol=rtol)
        assert gt.is_contiguous()
        torch.testing.assert_close(gt, grad.T, atol=atol, rtol=rtol)


@pytest.mark.parametrize('d,hq,hkv,window,dtype', [
    (64, 2, 2, None, torch.float32), (256, 2, 2, None, torch.float32),
    (64, 8, 4, 15, torch.bfloat16), (80, 8, 2, 69, torch.bfloat16),
])
def test_attention_tile_tails_and_shared_kv_gradients(d, hq, hkv, window, dtype):
    from a3.parallel.attention_kernels import flash_backward, flash_forward

    device = _device()
    gen = torch.Generator(device=device).manual_seed(336)
    n = 77
    q, k, v = (torch.randn((2, n, h, d), device=device, generator=gen, dtype=dtype).transpose(1, 2)
               for h in (hq, hkv, hkv))
    t = torch.arange(n, device=device)
    causal = window is not None
    docs = (t[None, :] >= torch.tensor([[31], [37]], device=device)).to(torch.int32) if causal else None
    out, tape = flash_forward(q, k, v, causal=causal, window=window or 0, docs=docs)
    dy = torch.randn(out.shape, device=device, generator=gen)
    grad = flash_backward(dy, tape)
    q64, k64, v64 = (x.detach().double().requires_grad_() for x in (q, k, v))
    scores = q64 @ k64.repeat_interleave(hq // hkv, dim=1).transpose(-2, -1) / d**0.5
    if causal:
        delta = t[:, None] - t[None, :]
        mask = (delta >= 0) & (delta < window) & (docs[:, :, None] == docs[:, None, :])
        scores = scores.masked_fill(~mask[:, None], -torch.inf)
    ref = torch.softmax(scores, dim=-1) @ v64.repeat_interleave(hq // hkv, dim=1)
    ref_grad = torch.autograd.grad(ref, (q64, k64, v64), dy.double())
    atol, rtol = (4e-5, 2e-5) if dtype == torch.float32 else (0.045, 0.04)
    torch.testing.assert_close(out, ref.float(), atol=atol, rtol=rtol)
    for got, want in zip(grad, ref_grad, strict=True):
        torch.testing.assert_close(got, want.float(), atol=atol, rtol=rtol)
