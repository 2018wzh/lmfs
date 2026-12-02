import math
from types import SimpleNamespace

import pytest
import torch

from a3.research.depth import AttentionResiduals, CoLA, ngpt_project_axis, ngpt_residual, unit_norm
from a3.research.memory import Engram


def _assert(actual, reference):
    torch.testing.assert_close(actual, reference.to(actual.dtype), atol=2e-6, rtol=3e-5)


def _leaf64(value):
    return value.detach().double().requires_grad_()


class _Weights:
    """Build isolated FP32 leaves without initializing the rest of a model."""

    def __init__(self, *, width=6, layers=2, vocab=41):
        self.device = torch.device('cpu')
        self.preset = SimpleNamespace(width=width, layers=layers, vocab=vocab)
        self.rng = torch.Generator().manual_seed(316)
        self.records = {}

    def _parameter(self, name, tensor, role, fan_in, fan_out, *, residual=True, project_axis=None):
        self.records[name] = tensor.requires_grad_()
        return tensor

    def _matrix(self, name, fan_in, fan_out, *, role='hidden', residual=False, std=None, project_axis=None):
        std = math.sqrt(2 / (fan_in + fan_out)) if std is None else std
        tensor = torch.randn(fan_out, fan_in, generator=self.rng) * std
        return self._parameter(name, tensor, role, fan_in, fan_out, residual=residual, project_axis=project_axis)


def test_cola_rank_one_range_nonlinearity_and_gradients():
    weights = _Weights(width=6)
    projection = CoLA(weights, 'projection', 11, 9)
    a, b = weights.records.values()
    x = torch.randn(2, 3, 11, generator=weights.rng).requires_grad_()
    actual = projection(x)
    assert a.shape == (1, 11) and b.shape == (9, 1)
    axis = b.detach()[:, 0]
    encoded = actual.detach() @ axis / (axis @ axis)
    _assert(actual, encoded.unsqueeze(-1) * axis)
    assert (actual + projection(-x)).abs().max() > 1e-3

    xa, aa, ba = map(_leaf64, (x, a, b))
    z = torch.einsum('...i,ri->...r', xa, aa)
    expected = torch.einsum('...r,or->...o', z / (1 + (-z).exp()), ba)
    probe = torch.randn(actual.shape, generator=weights.rng)
    _assert(actual, expected)
    for got, ref in zip(torch.autograd.grad(actual, (x, a, b), probe),
                        torch.autograd.grad(expected, (xa, aa, ba), probe.double())):
        _assert(got, ref)


def _depth_forward(mix, x, scales, shifts):
    state = mix.start(x)
    for scale, shift in zip(scales, shifts):
        state.append((state.mix() * scale + shift).tanh())
    return state.mix()


def _depth_reference(queries, x, scales, shifts, size):
    branches = []
    for i, q in enumerate(queries):
        grouped = [sum(branches[j:j + size]) for j in range(0, len(branches), size)]
        values = torch.stack([x, *grouped])
        keys = values / (values.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        scores = (keys * q).sum(-1)
        state = (values * scores.softmax(0).unsqueeze(-1)).sum(0)
        if i < len(scales):
            branches.append((state * scales[i] + shifts[i]).tanh())
    return state


def test_block_depth_zero_query_uses_mean_without_empty_source_or_lost_tail():
    model = _Weights(width=4, layers=4)
    mix = AttentionResiduals(model, block_size=6)
    x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    state = mix.start(x)
    _assert(state.mix(), x)
    outputs = [torch.roll(x, i, dims=-1) * (i + 1) for i in range(8)]
    for i, output in enumerate(outputs, 1):
        state.append(output)
        groups = [x, sum(outputs[:min(6, i)])]
        if i > 6:
            groups.append(sum(outputs[6:i]))
        _assert(state.mix(), sum(groups) / len(groups))


def test_depth_full_block_one_forward_and_backward_match():
    model = _Weights(width=6, layers=2)
    full = AttentionResiduals(model, block_size=None)
    single = AttentionResiduals(_Weights(width=6, layers=2), block_size=1)
    with torch.no_grad():
        for f, s in zip(full.queries, single.queries):
            f.copy_(torch.randn(f.shape, generator=model.rng) * 0.25)
            s.copy_(f)
    x = torch.randn(2, 3, 6, generator=model.rng).requires_grad_()
    scales = torch.randn(4, 6, generator=model.rng)
    shifts = torch.randn(4, 2, 3, 6, generator=model.rng)
    xd = _leaf64(x)
    queries = tuple(map(_leaf64, full.queries))
    reference = _depth_reference(queries, xd, scales.double(), shifts.double(), 1)
    probe = torch.randn(x.shape, generator=model.rng)
    grads = torch.autograd.grad(reference, (xd, *queries), probe.double())
    for mode in (full, single):
        result = _depth_forward(mode, x, scales, shifts)
        _assert(result, reference)
        for got, ref in zip(torch.autograd.grad(result, (x, *mode.queries), probe), grads):
            _assert(got, ref)


def test_ngpt_normalized_residual_is_invariant_to_positive_branch_scale():
    h = unit_norm(torch.tensor([[2., 1., -3.], [-4., 3., 5.]]))
    branch = torch.tensor([[0.4, 3., -0.1], [4., -1., 2.]], requires_grad=True)
    alpha = torch.tensor([-.05, .05, .05], requires_grad=True)
    out = ngpt_residual(h, branch, alpha)
    _assert(out, ngpt_residual(h, branch * torch.tensor([[2.], [100.]]), alpha))
    _assert(out.norm(dim=-1), torch.ones(2))
    bd, ad = _leaf64(branch), _leaf64(alpha)
    target = bd / bd.square().sum(-1, keepdim=True).sqrt()
    before = h.double() + ad.abs() * (target - h.double())
    expected = before / before.square().sum(-1, keepdim=True).sqrt()
    _assert(out, expected)
    for got, ref in zip(torch.autograd.grad(out.sum(), (branch, alpha)),
                        torch.autograd.grad(expected.sum(), (bd, ad))):
        _assert(got, ref)


@pytest.mark.parametrize('projections,axis', [
    (('embedding', 'readout', 'q', 'k', 'v', 'gate', 'up'), -1),
    (('o', 'down'), 0),
])
def test_ngpt_matrix_projection_normalizes_the_logical_vectors(projections, axis):
    weight = torch.arange(1, 16, dtype=torch.float32).reshape(3, 5)
    for projection in projections:
        projected = unit_norm(weight, ngpt_project_axis(projection))
        lengths = projected.norm(dim=axis)
        _assert(lengths, torch.ones_like(lengths))


def _hash_reference(tokens, docs, vocab):
    expected = []
    for n in (2, 3):
        for base in (257, 263):
            rows = []
            for ids, segments in zip(tokens.tolist(), docs.tolist()):
                row = []
                for t in range(len(ids)):
                    suffix = [ids[j] if j >= 0 and segments[j] == segments[t] else vocab
                              for j in range(t + 1 - n, t + 1)]
                    row.append(sum(token * base**power for power, token in enumerate(reversed(suffix))) % 4093)
                rows.append(row)
            expected.append(torch.tensor(rows))
    return expected


def _memory_reference(hidden, docs, retrieved, key, value, conv):
    def rms(x):
        return x / (1e-5 + x.square().mean()).sqrt()

    batches = []
    for hx, segments, reads in zip(hidden, docs.tolist(), retrieved):
        previous, tokens = [], []
        for t, (x, r) in enumerate(zip(hx, reads)):
            k, v = key.mv(r), value.mv(r)
            gate = (rms(x).dot(rms(k)) / math.sqrt(len(x))).sigmoid()
            gated = gate * v
            previous.append(rms(gated))
            filtered = sum(conv[lag] * previous[t - 3 * lag] for lag in range(4)
                           if t >= 3 * lag and segments[t] == segments[t - 3 * lag])
            tokens.append(gated + filtered / (1 + (-filtered).exp()))
        batches.append(torch.stack(tokens))
    return torch.stack(batches)


def test_engram_hashes_memory_gate_convolution_and_sparse_lookup_gradients():
    model = _Weights(width=4)
    memory = Engram(model, 'memory')
    tokens = torch.tensor([[5, 1, 7, 4, 5, 1, 7, 4, 5, 1, 7, 4, 5, 1]] * 2)
    docs = torch.tensor([[0] * 4 + [1] * 10, [2] * 4 + [3] * 10])
    addresses = _hash_reference(tokens, docs, model.preset.vocab)
    for got, ref in zip(memory.hash_addresses(tokens, docs), addresses, strict=True):
        torch.testing.assert_close(got, ref)

    h = torch.randn(2, 14, 4, generator=model.rng).requires_grad_()
    hm, km, vm, cm = map(_leaf64, (h, memory.key, memory.value, memory.conv))
    # The reference differentiates the occurrences independently, then explicitly scatters
    # them back to the lookup rows. Repeated hashes therefore test accumulation, not copying.
    rm = _leaf64(torch.cat([table[address] for table, address in zip(memory.tables, addresses)], dim=-1))
    reference = _memory_reference(hm, docs, rm, km, vm, cm)
    result = memory(h, tokens, docs)
    _assert(result, reference)
    assert not torch.allclose(result[0, 0], result[1, 0])  # same suffix, a different context gate

    probe = torch.randn(result.shape, generator=model.rng)
    dr, *dense_refs = torch.autograd.grad(reference, (rm, hm, km, vm, cm), probe.double())
    actual_grads = torch.autograd.grad(result, (h, memory.key, memory.value, memory.conv, *memory.tables), probe)
    for got, ref in zip(actual_grads[:4], dense_refs, strict=True):
        _assert(got, ref)
    for i, (address, got) in enumerate(zip(addresses, actual_grads[4:], strict=True)):
        expected = torch.zeros_like(got, dtype=torch.float64)
        contributions = dr[..., i * 32:(i + 1) * 32].reshape(-1, 32)
        expected.index_add_(0, address.flatten(), contributions)
        _assert(got, expected)
        untouched = torch.ones(got.shape[0], dtype=torch.bool)
        untouched[address.unique()] = False
        assert torch.count_nonzero(got[untouched]) == 0

    # No sentence prefix or dilated tap may cross the document boundary.
    changed = tokens.clone()
    changed[:, :4] += 3
    changed[:, 9:] += 3
    with torch.no_grad():
        _assert(memory(h, changed, docs)[:, 4:9], result[:, 4:9])
        _assert(memory(h[:, :1], tokens[:, :1]), result[:, :1])
