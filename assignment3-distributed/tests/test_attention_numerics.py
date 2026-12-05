import os

import pytest
import torch

from a3.parallel import attention_kernels as flash


pytestmark = pytest.mark.skipif(os.environ.get('A3_GPU_TESTS') != '1', reason='requires explicitly allocated A100 devices')


def _device():
    if torch.cuda.device_count() != 2 or any(torch.cuda.get_device_capability(i) != (8, 0) for i in range(2)):
        pytest.fail('Requires exactly two allocated SM80 devices')
    return torch.device('cuda', 0)


def _reference(q, k, v, dy, scale, visible=None):
    q, k, v = q.double(), k.double(), v.double().requires_grad_()
    share = q.shape[1] // k.shape[1]
    kh = k.repeat_interleave(share, dim=1)
    score = q @ kh.transpose(-1, -2)
    if scale < 0:
        score = -score
    masked = score if visible is None else score.masked_fill(~visible, -torch.inf)
    logits = (score - masked.amax(-1, keepdim=True)) * abs(scale)
    if visible is not None:
        logits = logits.masked_fill(~visible, -torch.inf)
    logits.requires_grad_()
    y = logits.softmax(dim=-1) @ v.repeat_interleave(share, dim=1)
    ds, dv = torch.autograd.grad(y, (logits, v), dy.double())
    # Contract first in the oracle too: near-zero roundoff would otherwise be
    # amplified on the large-scale cases, even with FP64 operands.
    dq = (ds @ kh) * scale
    dk = (ds.transpose(-1, -2) @ q).unflatten(1, (k.shape[1], share)).sum(2) * scale
    return y.float(), dq.float(), dk.float(), dv.float()


def test_bf16_attention_keeps_fp32_upstream_gradient_bits():
    q = torch.full((1, 1, 1, 1), 2., dtype=torch.bfloat16, device=_device())
    v = torch.full_like(q, 3.)
    dy = torch.full(q.shape, 1. + 2**-10, dtype=torch.float32, device=q.device)
    out, tape = flash.flash_forward(q, q, v)
    dq, dk, dv = flash.flash_backward(dy, tape)
    torch.testing.assert_close(out, v.float(), atol=0, rtol=0)
    torch.testing.assert_close(dq, torch.zeros_like(dq), atol=0, rtol=0)
    torch.testing.assert_close(dk, torch.zeros_like(dk), atol=0, rtol=0)
    torch.testing.assert_close(dv, dy, atol=0, rtol=0)


def test_training_attention_rounds_contractions_without_rounding_softmax_delta():
    from a3.train.ops import attention

    device = _device()
    q = torch.zeros((1, 1, 2, 1), dtype=torch.bfloat16, device=device)
    k = torch.tensor([-1., 1.], dtype=q.dtype, device=device).view_as(q)
    v = torch.tensor([1., 3.], dtype=q.dtype, device=device).view_as(q).requires_grad_()
    dy = torch.tensor([1. + 7 * 2**-11, 1. + 2**-9], dtype=torch.float32, device=device).view_as(q)
    docs = torch.zeros((1, 2), dtype=torch.int64, device=device)

    output = attention(q, k, v, window=2, docs=docs)
    (dv,) = torch.autograd.grad(output, v, dy)
    # Rounding each dO before its contraction gives exactly 1 + 0.5
    # for the first value; preserving dO through the dot would round higher.
    torch.testing.assert_close(dv.flatten(), v.new_tensor([1.5, .5]), atol=0, rtol=0)

    _, tape = flash.flash_forward(q, k, v, window=2, docs=docs)
    dq, _, _ = flash.flash_backward(dy, tape, match_qkv_dtype=True)
    # This dQ differs if dO is rounded before the FP32 softmax delta reduction.
    torch.testing.assert_close(dq[0, 0, 1, 0], dy.new_tensor(1. - 2**-9), atol=0, rtol=0)


def test_mixed_precision_gqa_vjp_with_strides_and_segment_boundaries():
    device = _device()
    tokens, dim = 80, 129  # Forward/backward use different tile sizes in this path.

    def strided(heads, dtype):
        return torch.zeros((2, tokens, heads, dim * 2), dtype=dtype, device=device).transpose(1, 2)[..., ::2]

    q, k, v = (strided(heads, torch.bfloat16) for heads in (4, 2, 2))
    dy = strided(4, torch.float32)
    sign = 2 * (torch.arange(tokens, device=device) % 2) - 1
    q[..., 0] = 1
    k[..., 0] = 2
    k[..., 1] = sign
    v[..., 2] = 2 + sign
    dy[..., 2] = torch.tensor([1 + 2**-10, 2 + 2**-9, .5 + 2**-11, 1 + 2**-9], device=device)[None, :, None]
    docs = torch.tensor([[7] * 64 + [8] * 8 + [7] * 8,
                         [9] * 8 + [4] * 8 + [9] * 64], device=device)
    segments = torch.tensor([[0] * 64 + [1] * 8 + [2] * 8,
                             [0] * 8 + [1] * 8 + [2] * 64], device=device)
    keep = (segments[:, :, None] == segments[:, None, :])[:, None]
    out, tape = flash.flash_forward(q, k, v, docs=docs, scale=.5)
    expected = _reference(q, k, v, dy, .5, keep)
    for got, want in zip((out, *flash.flash_backward(dy, tape)), expected, strict=True):
        torch.testing.assert_close(got, want, atol=1e-6, rtol=2e-6)


@pytest.mark.parametrize('scale', [1e38, 3e38, -1e38, -1e100, 0.])
def test_scale_anchors_across_tiles_and_has_a_uniform_zero_branch(scale):
    device = _device()
    shape = (1, 1, 64, 1)
    q = torch.full(shape, 2., device=device)
    k = torch.tensor([1.] * 32 + [2.] * 32, device=device).view(shape)
    v = torch.tensor([5., 7.] * 16 + [1., 3.] * 16, device=device).view(shape)
    dy = torch.zeros_like(q)
    dy[..., 0, :] = 1
    if scale == 0:
        # A zero scale discards the raw scores even if the FP32 dot would overflow.
        q.mul_(1e30)
        k.mul_(1e30)
    if scale == -1e100:
        # Cancel the enormous per-query dK contributions before multiplying by the scale.
        dy[..., 1, :] = -1
    out, tape = flash.flash_forward(q, k, v, scale=scale)
    expected = _reference(q, k, v, dy, scale)
    for got, want in zip((out, *flash.flash_backward(dy, tape)), expected, strict=True):
        torch.testing.assert_close(got, want, atol=1e-6, rtol=2e-6)


@pytest.mark.parametrize('presegmented', [False, True])
def test_disjoint_runs_of_one_label_have_no_attention_or_vjp_path(presegmented):
    device = _device()
    q = torch.ones((1, 1, 4, 1), device=device)
    docs = torch.tensor([[0, 1, 1, 2] if presegmented else [7, 8, 8, 7]], device=device)
    v = torch.arange(1, 5, dtype=torch.float32, device=device).view_as(q)
    dy = torch.zeros_like(q)
    dy[..., -1, :] = 1
    out, tape = flash.flash_forward(q, q, v, docs=docs, window=4, presegmented=presegmented)
    _, _, dv = flash.flash_backward(dy, tape)
    v = v.clone()
    v[..., 0, :] += 17
    changed, _ = flash.flash_forward(q, q, v, docs=docs, window=4, presegmented=presegmented)
    torch.testing.assert_close(out[..., -1, :], changed[..., -1, :], atol=0, rtol=0)
    torch.testing.assert_close(dv, dy, atol=0, rtol=0)


def test_flash_grid_handles_65536_batch_head_pairs():
    device = _device()
    shape = (256, 256, 1, 1)
    q = torch.ones(shape, device=device, dtype=torch.bfloat16)
    v = torch.arange(256, device=device, dtype=torch.bfloat16).view(1, 256, 1, 1).expand(shape)
    dy = v.transpose(0, 1)
    out, tape = flash.flash_forward(q, q, v)
    dq, dk, dv = flash.flash_backward(dy, tape)
    torch.testing.assert_close(out, v.float(), atol=0, rtol=0)
    torch.testing.assert_close(dq, torch.zeros_like(dq), atol=0, rtol=0)
    torch.testing.assert_close(dk, torch.zeros_like(dk), atol=0, rtol=0)
    torch.testing.assert_close(dv, dy.float(), atol=0, rtol=0)


def test_flash_offsets_widen_before_stride_multiplication():
    global _tl, _offsets
    import triton
    import triton.language as _tl

    flash._a3_attention_jit()
    _offsets = flash._a3_attn_offsets

    @triton.jit
    def probe(OUT, S: _tl.constexpr):
        pair = _tl.program_id(0)
        i = _tl.arange(0, 4)
        got = _offsets(pair // 2, pair % 2, i + 1, i + 1, S)
        _tl.store(OUT + pair * 16 + i[:, None] * 4 + i[None, :], got)

    strides = (1 << 34, 1 << 33, 1 << 30, 1 << 29)
    actual = torch.empty((2, 2, 4, 4), dtype=torch.int64, device=_device())
    probe[(4,)](actual, strides)
    expected = torch.tensor([b * strides[0] + h * strides[1] + r * strides[2] + c * strides[3]
                             for b in range(2) for h in range(2) for r in range(1, 5) for c in range(1, 5)],
                            dtype=torch.int64).view(actual.shape)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
