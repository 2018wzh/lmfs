"""Allocation-only numerical gates for the DDP rescreen."""

from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from math import isclose, isfinite, sqrt
from tempfile import TemporaryFile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from ..owt import SEQ, VALID_NUM, Corpus, verify_manifest
from ..presets import get_preset
from .loop import Trainer, validate

_SEED = 336
_BF16_TOL = dict(atol=0.024, rtol=0.015)
_STREAM_ELEMENTS = 1 << 20


def _all_values(value, size):
    values = [None] * size
    dist.all_gather_object(values, value)
    return values


def _close(label, actual, expected, **tolerance):
    torch.testing.assert_close(actual, expected.to(actual.dtype), msg=lambda message: f'{label}: {message}',
                               **(tolerance or _BF16_TOL))


def _check_vjp(names, actual, expected, leaves):
    for name, got, ref, leaf in zip(names, actual, expected, leaves, strict=True):
        if got is None:
            got = torch.zeros_like(leaf)
        if ref is None:
            ref = torch.zeros_like(leaf)
        _close(name, got, ref)


class _ProbeWeights:
    def __init__(self, preset, device):
        self.preset, self.device = preset, device
        self.gen = torch.Generator(device=device).manual_seed(_SEED)
        self.params = {}

    def _parameter(self, name, value, *_args, **_kwargs):
        value.requires_grad_()
        self.params[name] = value
        return value

    def _matrix(self, name, fan_in, fan_out, **_kwargs):
        value = torch.randn((fan_out, fan_in), generator=self.gen, device=self.device) * 0.13
        return self._parameter(name, value)


def _reference_routes(x, full, rank, router, experts):
    # Eager per-expert BF16 projection oracle. Compute the global objective
    # with all routes but pass only the local per-token auxiliary derivative.
    from .ops import linear

    logits = torch.stack([x.float() @ router.T if r == rank else q.float() @ router.detach().T
                          for r, q in enumerate(full)])
    rows = logits.flatten(0, 1)
    picks = rows.detach().argsort(dim=1, descending=True, stable=True)[:, :2].reshape(*logits.shape[:2], 2)
    counts = torch.bincount(picks.flatten(), minlength=len(experts))
    fraction = counts.float() / picks.numel()
    probs = logits.softmax(-1)
    z = logits.logsumexp(-1).square()
    global_aux = .08 * probs.mean((0, 1)).dot(fraction) + .001 * z.mean()
    local_aux = .08 * probs[rank].mean(0).dot(fraction) + .001 * z[rank].mean()
    aux = global_aux.detach() + (local_aux - local_aux.detach())
    picked = picks[rank]
    mix = logits[rank].gather(1, picked).softmax(1)
    output = torch.zeros_like(x, dtype=torch.float32)
    for expert, (gate, up, down) in enumerate(experts):
        token, route = torch.where(picked == expert)
        if token.numel():
            source = x[token]
            g = linear(source, gate).float()
            mult = (g * g.sigmoid() * linear(source, up).float()).bfloat16()
            branch = linear(mult, down)
            output = output.index_add(0, token, branch.float() * mix[token, route, None])
    return output.to(x.dtype), aux, counts.tolist()


def _moe_case(device, rank, size, layout):
    from ..research.expert_kernels import _expert_jit
    from ..research.experts import SparseExperts, router_auxiliary

    registry = _ProbeWeights(replace(get_preset('d329', tiny=True), moe_width=37), device)
    moe = SparseExperts(registry, 'probe')
    with torch.no_grad():
        moe.router.zero_()
        moe.router[:, 0] = torch.tensor([1., 1., -1., -1., .3, -.3, 0., 0.], device=device)
        moe.router[:, 1] = torch.tensor([0., 0., .1, -.1, .9, -.9, .4, -.4], device=device)
    weights = {name: value.detach().clone().requires_grad_() for name, value in registry.params.items()}
    ref_router = weights['probe.router']
    ref_experts = tuple(tuple(weights[f'probe.experts.{i}.{kind}'] for kind in ('gate', 'up', 'down'))
                        for i in range(8))
    rows = 41 if layout == 'shared' else 37
    call_count = 2 if layout == 'shared' else 1
    full = torch.randn((call_count, size, rows, 32), generator=registry.gen, device=device).bfloat16() * .35
    if layout == 'skewed':
        full[..., 0] = 1
        full[..., 1] = 0
    else:
        signs = torch.arange(rows, device=device)
        full[:, 0, :, 0] = torch.where(signs.remainder(3) == 0, 1., -1.)
        full[:, 1, :, 0] = torch.where(signs.remainder(5) == 0, -1., 1.)
        if call_count > 1:
            full[1, ..., 0].neg_()
    x = [value[rank].detach().requires_grad_() for value in full]
    ref_x = [value.detach().clone().requires_grad_() for value in x]
    stats = []
    with patch.object(dist, 'all_reduce', wraps=dist.all_reduce) as reduce:
        out = [moe(value, training=True, route_stats=stats)[0] for value in x]
        aux = router_auxiliary(stats)
    expected = [_reference_routes(value, batch, rank, ref_router, ref_experts)
                for value, batch in zip(ref_x, full, strict=True)]
    ref_aux = sum(item[1] for item in expected)
    signals = [torch.randn(y.shape, generator=registry.gen, device=device).bfloat16() for y in out]

    def objective(outputs, router):
        return sum((value.float() * signal.float()).sum() for value, signal in zip(outputs, signals, strict=True)) + rows * router

    actual_leaves = (*x, *registry.params.values())
    grad = torch.autograd.grad(objective(out, aux), actual_leaves, allow_unused=True)
    ref_grad = torch.autograd.grad(objective([item[0] for item in expected], ref_aux),
                                   (*ref_x, *weights.values()), allow_unused=True)
    if len(stats) != call_count or reduce.call_count != 1:
        raise AssertionError(f'Expected {call_count} layer statistics in one microbatch SUM, got {len(stats)}/{reduce.call_count}')
    for i, (value, (ref, _, _)) in enumerate(zip(out, expected, strict=True)):
        _close(f'{layout} output {i}', value, ref)
    _close(f'{layout} router auxiliary', aux, ref_aux, atol=1e-6, rtol=1e-5)
    _check_vjp([*(f'dX{i}' for i in range(call_count)), *registry.params], grad, ref_grad, actual_leaves)
    kernel = _expert_jit()['weight_grad']
    cache = kernel.cache[device.index] if hasattr(kernel, 'cache') else kernel.device_caches[device.index][0]
    if not cache:
        raise AssertionError('CUDA MoE backward did not launch the grouped expert weight gradient kernel')
    return {'route_counts': [item[2] for item in expected], 'stats_all_reduces': reduce.call_count,
            'dw_signatures': len(cache), 'calls': call_count, 'tokens_per_rank': rows}


def _moe_model_case(device, rank, variant):
    from .model import Model

    p = replace(get_preset('d329', tiny=True), variant=variant, heads=4, moe_width=37)
    model = Model(p, device, seed=_SEED)
    ids = (torch.arange(2 * (p.seq + 1), device=device).reshape(2, -1) + rank * 7) % p.vocab
    with patch.object(dist, 'all_reduce', wraps=dist.all_reduce) as reduce:
        nll, _, _, auxiliary = model.losses(ids, training=True)
    if reduce.call_count != 1 or reduce.call_args.args[0].shape != (p.layers, 17):
        raise AssertionError(f'{variant} must reduce all effective layer statistics in one microbatch')
    (nll.sum() + nll.numel() * auxiliary).backward()
    router_grads = [record.tensor.grad for name, record in model.params.items() if name.endswith('.moe.router')]
    expected_routers = p.layers if variant == 'moe' else p.layers // 2
    if len(router_grads) != expected_routers or not all(g is not None and torch.isfinite(g).all().item()
                                                      and g.count_nonzero().item() for g in router_grads):
        raise AssertionError(f'{variant} did not backpropagate to all physical routers')
    return {'effective_layers': p.layers, 'physical_routers': expected_routers, 'stats_all_reduces': 1}


def _depth_run(x, queries, block_size, residuals=None):
    completed, partial = [x], None
    if residuals is not None:
        state = residuals.start(x)
    mixes = []
    for i, query in enumerate(queries):
        for _ in range(2 if i == 2 else 1):
            if residuals is not None:
                result = state.mix()
            else:
                matrix = torch.stack(completed if partial is None else [*completed, partial])
                normalized = matrix * (matrix.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
                result = (matrix * (normalized @ query).softmax(0).unsqueeze(-1)).sum(0)
            mixes.append(result)
        if i + 1 == len(queries):
            break
        branch = (.4 * result + .2 * x + i * .13).tanh()
        if residuals is not None:
            state.append(branch)
        elif block_size is None:
            completed.append(branch)
        else:
            partial = branch if partial is None else partial + branch
            if (i + 1) % block_size == 0:
                completed.append(partial)
                partial = None
    return mixes


def _depth_case(device, block_size):
    from ..research.depth import AttentionResiduals

    registry = _ProbeWeights(SimpleNamespace(width=37, layers=3), device)
    residuals = AttentionResiduals(registry, block_size=block_size)
    with torch.no_grad():
        for query in residuals.queries:
            query.copy_(torch.randn(query.shape, generator=registry.gen, device=device) * 0.2)
    x = torch.randn((3, 11, 37), generator=registry.gen, device=device, requires_grad=True)
    actual = _depth_run(x, residuals.queries[:6], block_size, residuals)
    rx = x.detach().double().requires_grad_()
    rq = [q.detach().double().requires_grad_() for q in residuals.queries[:6]]
    expected = _depth_run(rx, rq, block_size)
    vjp = [torch.randn(y.shape, generator=registry.gen, device=device) for y in actual]
    for i, (got, ref) in enumerate(zip(actual, expected, strict=True)):
        _close(f'AttnRes y{i}', got, ref, atol=6e-5, rtol=5e-5)
    ag = torch.autograd.grad(actual, (x, *residuals.queries[:6]), vjp)
    eg = torch.autograd.grad(expected, (rx, *rq), [dy.double() for dy in vjp])
    for i, (got, ref) in enumerate(zip(ag, eg, strict=True)):
        _close(f'AttnRes VJP {i}', got, ref, atol=2e-4, rtol=1e-4)
    return {'mixes': len(actual), 'block_size': block_size}


def _cautious_case(device):
    from .optim import Optimizer

    rate, norm = .002, 3.
    p = replace(get_preset('d329', tiny=True), cautious=True, cwd=True)
    shapes = {'floor': (1073,), 'cwd': (3, 173), 'zero_keep': (1, 517)}
    params = {}
    grads = {}
    for name, shape in shapes.items():
        n = int(np.prod(shape))
        params[name] = SimpleNamespace(tensor=torch.linspace(-.15, .15, n, device=device).reshape(shape),
                                       role='hidden', decay_scale=1., eps_scale=1., lr_scale=1., project_axis=None)
        grads[name] = torch.linspace(-.02, .02, n, device=device).reshape(shape)
    optimizer = Optimizer(params, p)
    expected = {}
    for name, record in params.items():
        g = grads[name]
        if name == 'zero_keep':
            g.zero_()
        m, v = optimizer.moments[name]
        m.copy_(-g)
        if name == 'floor':
            m[::512] = g[::512]
        elif name == 'cwd':
            m[:, ::3] = g[:, ::3]
        v.fill_(.002)
        expected[name] = (record.tensor.double(), m.double(), v.double())
    counts = {}
    for step in (1, 2):
        optimizer.step(grads, rate, norm)
        for name, (weight, m, v) in expected.items():
            g = grads[name].double()
            m.mul_(.9).add_(g / norm, alpha=.1)
            v.mul_(.95).add_((g / norm).square(), alpha=.05)
            direction = (m / (1 - .9**step)) / ((v / (1 - .95**step)).sqrt() + 1e-8)
            keep = direction * g > 0
            counts[name] = keep.count_nonzero().item()
            direction = direction * keep / keep.double().mean().clamp_min(.01)
            if weight.ndim == 2:
                direction += .1 * weight * (direction * weight >= 0)
            weight.add_(direction, alpha=-rate)
            for label, got, ref in zip(('weight', 'm', 'v'), (params[name].tensor, *optimizer.moments[name]),
                                       (weight, m, v), strict=True):
                _close(f'cautious {name} {label} step {step}', got, ref, atol=3e-7, rtol=3e-6)
    return {'kept_elements': counts, 'updates': 2}


def _cce_case(device):
    from .ops import linear_nll

    gen = torch.Generator(device=device).manual_seed(_SEED)
    x = (torch.randn((137, 33), generator=gen, device=device) * .35).requires_grad_()
    w = (torch.randn((4097, 33), generator=gen, device=device) * .35).requires_grad_()
    ids = (torch.arange(137, device=device) * 39).remainder(len(w))
    ids[::11], ids[-1] = -1, len(w) - 1
    vjp = torch.randn((len(x),), generator=gen, device=device)
    results = []
    for streaming in (False, True):
        loss = linear_nll(x, w, ids, cap=3., scale=.63, cce=streaming, token_tile=47, vocab_tile=1024)
        dh, dw = torch.autograd.grad(loss, (x, w), vjp)
        if loss[ids == -1].count_nonzero().item() or dh[ids == -1].count_nonzero().item():
            raise AssertionError('Ignored CCE rows must have exactly zero loss and dH')
        results.append((loss.detach(), dh, dw))
    for label, actual, expected in zip(('NLL', 'dH', 'dW'), results[1], results[0], strict=True):
        _close(f'CCE {label}', actual, expected)
    return {'rows': len(x), 'vocab': len(w), 'ignored': (ids == -1).sum().item(), 'cap': 3., 'scale': .63}


def _cce_benchmark(device):
    from .ops import linear_nll

    gen = torch.Generator(device=device).manual_seed(_SEED)
    x = torch.randn((8192, 1024), generator=gen, device=device, dtype=torch.bfloat16).requires_grad_()
    w = (torch.randn((32000, 1024), generator=gen, device=device) / 32).requires_grad_()
    ids = torch.arange(len(x), device=device) * 19 % len(w)
    measurements = {}
    for label, streaming in (('materialized', False), ('streaming', True)):
        for measure in (False, True):
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            loss = linear_nll(x, w, ids, cap=30., cce=streaming)
            dh, dw = torch.autograd.grad(loss.sum(), (x, w))
            torch.cuda.synchronize(device)
            if measure:
                measurements[label] = {'seconds': perf_counter() - start,
                                       'additional_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) - baseline,
                                       'loss': loss.mean().item()}
                if not all(torch.isfinite(value).all().item() for value in (loss, dh, dw)):
                    raise FloatingPointError(f'{label} CCE benchmark produced a nonfinite tensor')
            del loss, dh, dw
    first, second = (measurements[k]['loss'] for k in ('materialized', 'streaming'))
    if abs(first - second) > _BF16_TOL['atol']:
        raise AssertionError(f'CCE benchmark loss disagreement: {first}/{second}')
    return {'shape': [8192, 32000, 1024], 'measurements': measurements}


def ddp_rescreen(device, rank, size):
    cases = [*(('moe_' + layout, lambda layout=layout: _moe_case(device, rank, size, layout))
               for layout in ('skewed', 'rerouted', 'shared')),
             *(('model_' + variant, lambda variant=variant: _moe_model_case(device, rank, variant))
               for variant in ('moe', 'looped_moe')),
             ('attnres_full', lambda: _depth_case(device, None)),
             ('attnres_block', lambda: _depth_case(device, 2)),
             ('cautious_adam', lambda: _cautious_case(device)),
             ('cce', lambda: _cce_case(device)),
             ('cce_8192x32000', lambda: _cce_benchmark(device))]
    reports = {}
    for name, run in cases:
        error, metrics = None, None
        try:
            metrics = run()
            if name in ('moe_rerouted', 'moe_shared') and reports['moe_skewed']['passed']:
                if metrics['dw_signatures'] != reports['moe_skewed']['metrics']['dw_signatures']:
                    raise AssertionError('Changing expert route lengths added a dW JIT signature')
        except (AssertionError, FloatingPointError, RuntimeError, ValueError) as exc:
            error = f'{type(exc).__name__}: {exc}'
        errors = _all_values(error, size)
        reports[name] = {'passed': not any(errors), 'errors': errors, 'metrics': metrics}
    return {'passed': all(item['passed'] for item in reports.values()), 'cases': reports}


class _TrackedCorpus:
    def __init__(self, corpus):
        self.corpus, self.ids = corpus, corpus.ids
        self.batches = []

    def batch(self, offsets, seq, *, docs=False):
        self.batches.append(offsets.tolist())
        return self.corpus.batch(offsets, seq, docs=docs)


def _epoch_offsets(n, seq):
    tail, head = (np.random.Generator(np.random.PCG64(_SEED + epoch)).permutation(n)[slots] * seq
                  for epoch, slots in enumerate((slice(-2, None), slice(14))))
    return np.concatenate((tail, head)).tolist()


def _interleave_offsets(rank_batches):
    return [offset for step in zip(*rank_batches, strict=True) for batch in step for offset in batch]


def _chunks(tensor):
    return tensor.detach().view(-1).split(_STREAM_ELEMENTS)


def _read_chunk(file, count):
    values = np.fromfile(file, dtype=np.float32, count=count)
    if len(values) != count:
        raise OSError('Truncated XL probe reference')
    return values


def _layer(name):
    return '.'.join(name.split('.')[:2]) if name.startswith('layers.') else name


def _add_stats(dst, src):
    dst[:4] += src[:4]
    dst[4] = max(dst[4], src[4])
    dst[5] += src[5]


def _pair_stats(actual, expected):
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    error = a - b
    return np.asarray([np.einsum('i,i->', error, error), np.einsum('i,i->', b, b),
                       np.einsum('i,i->', a, a), np.einsum('i,i->', a, b),
                       np.abs(error).max(), len(a)])


def _summarize(stats):
    error, reference, actual, dot, max_abs, count = (float(value) for value in stats)
    finite = all(isfinite(value) for value in (error, reference, actual, dot, max_abs))
    relative = sqrt(error / reference) if finite and reference else (0. if finite and not error else None)
    cosine = dot / sqrt(reference * actual) if finite and reference and actual else None
    return {'relative_l2': relative, 'cosine': cosine, 'max_abs': max_abs if finite else None,
            'elements': int(count), 'finite': finite}


def _aggregate_comparison(parts):
    out = {}
    for kind in ('gradient', 'parameter_delta'):
        layers = {}
        for part in parts:
            for layer, stats in part[kind].items():
                _add_stats(layers.setdefault(layer, np.zeros(6)), np.asarray(stats))
        total = np.zeros(6)
        for stats in layers.values():
            _add_stats(total, stats)
        out[kind] = {'global': _summarize(total), 'layers': {key: _summarize(value) for key, value in layers.items()}}
        out[kind]['anomalous_layers'] = [key for key, row in out[kind]['layers'].items()
                                         if not row['finite'] or row['relative_l2'] is None
                                         or row['relative_l2'] > .03]
    return out


class _XLStream:
    """On-disk FP32 raw, gradient, and delta streams for one rank's leaf partition."""

    def __init__(self, files, capture):
        self.raw, self.gradient, self.delta = files
        self.capture = capture
        self.raw.seek(0)
        self.gradient.seek(0)
        self.delta.seek(0)
        self.compare = {'gradient': {}, 'parameter_delta': {}}
        self.mismatched = 0
        self.nbytes = 0
        self.digest = sha256()
        self.errors = []
        self.steps = []

    def _record(self, kind, name, actual, stream):
        if self.capture:
            if not np.isfinite(actual).all():
                raise FloatingPointError(f'XL {kind} {name} contains nonfinite evidence')
            actual.tofile(stream)
        else:
            expected = _read_chunk(stream, actual.size)
            stats = self.compare[kind].setdefault(_layer(name), np.zeros(6))
            _add_stats(stats, _pair_stats(actual, expected))

    def before_step(self, tensors, grads):
        for name, param in tensors.items():
            for p, g in zip(_chunks(param), _chunks(grads[name]), strict=True):
                raw = p.cpu().numpy()
                if self.capture:
                    self.digest.update(raw)
                    raw.tofile(self.raw)
                    self.nbytes += raw.nbytes
                else:
                    self.mismatched += np.count_nonzero(raw != _read_chunk(self.raw, raw.size))
                self._record('gradient', name, g.cpu().numpy(), self.gradient)
        self.raw.seek(0)

    def after_step(self, tensors):
        for name, param in tensors.items():
            for p in _chunks(param):
                raw = _read_chunk(self.raw, p.numel())
                self._record('parameter_delta', name, p.cpu().numpy() - raw, self.delta)

    def wrap(self, step, tensors):
        def capture_step(grads, lr, norm, *, clip=1.):
            actual_norm = float(norm)
            self.steps.append({'lr': float(lr), 'grad_norm': actual_norm,
                               'clip_coefficient': min(1., clip / max(torch.finfo(torch.float32).tiny, actual_norm))})
            try:
                self.before_step(tensors, grads)
            except (OSError, FloatingPointError) as exc:
                self.errors.append(str(exc))
            step(grads, lr, norm, clip=clip)
            if not self.errors:
                try:
                    self.after_step(tensors)
                except (OSError, FloatingPointError) as exc:
                    self.errors.append(str(exc))
        return capture_step


def _probe_partitions(reducer, size):
    if reducer.sharded:
        return reducer.owners
    return {name: index % size for index, name in enumerate(reducer.tensors)}


@torch.no_grad()
def _frozen_validation(trainer, raw, partitions, rank, size, device):
    # Restore the weights-only snapshot in place; this does not allocate a
    # second XL or read optimizer state. Both traversals see the same leaves.
    raw.seek(0)
    error = None
    try:
        for name, tensor in trainer.reducer.tensors.items():
            if partitions[name] == rank:
                for piece in _chunks(tensor):
                    piece.copy_(torch.from_numpy(_read_chunk(raw, piece.numel())))
    except (OSError, RuntimeError) as exc:
        error = str(exc)
    errors = _all_values(error, size)
    if any(errors):
        raise OSError(f'Unable to restore frozen XL weights: {errors}')
    for name, tensor in trainer.reducer.tensors.items():
        dist.broadcast(tensor, src=partitions[name])
    p = trainer.model.preset
    rows = []
    try:
        for mb in (1, 2):
            trainer.model.preset = replace(p, microbatch=mb)
            start = perf_counter()
            row = validate(trainer.model, trainer.valid, trainer.average, 0, rank, size, device)
            rows.append({**row, 'microbatch': mb, 'seconds': perf_counter() - start})
    finally:
        trainer.model.preset = p
    expected = VALID_NUM * SEQ
    consistent = all(row['count'] == expected and row['shape'] == [VALID_NUM, SEQ]
                     and row['rank_shapes'] == [[VALID_NUM // size, SEQ]] * size
                     and row['loss'] == row['nll_sum'] / expected for row in rows)
    delta = abs(rows[0]['loss'] - rows[1]['loss'])
    return {'passed': consistent and delta <= .005, 'expected_count': expected,
            'nll_abs_difference': delta, 'measurements': rows}


def _capacity_trial(trainer, offset):
    # A second local backward keeps prior gradient storage live across the
    # forward. No collectives are armed, so an OOM here is a capacity result.
    ids, docs = trainer.train.corpus.batch(offset, trainer.p.seq, docs=trainer.p.doc)
    x = torch.from_numpy(ids).to(trainer.device)
    d = torch.from_numpy(docs).to(trainer.device) if docs is not None else None
    for _ in range(2):
        loss = trainer.model.losses(x, d, training=True)[0].sum()
        loss.backward()
        del loss
    torch.cuda.synchronize(trainer.device)


def _layout_result(p, train, valid, rank, size, device, files, offsets, *, baseline=None, official=False):
    capture = baseline is None
    result = {'microbatch': p.microbatch, 'accum': p.accum, 'recompute': p.recompute,
              'recompute_every': p.recompute_every, 'overlap': p.overlap, 'passed': False}
    corpus = _TrackedCorpus(train)
    trainer, error = None, None
    try:
        try:
            trainer = Trainer(p, corpus, valid, rank=rank, size=size, device=device, seed=_SEED)
            start = rank * p.microbatch
            _capacity_trial(trainer, offsets[start:start + p.microbatch])
        except (OSError, ValueError, RuntimeError) as exc:
            error = (isinstance(exc, torch.cuda.OutOfMemoryError), f'{type(exc).__name__}: {exc}')
        errors = [item for item in _all_values(error, size) if item is not None]
        if errors:
            status = 'oom' if all(item[0] for item in errors) else 'failed_numerical'
            return {**result, 'status': status, 'errors': [item[1] for item in errors]}

        trainer.reducer.begin()  # release the capacity-trial gradients
        epoch_start = trainer.sampler.n - 2
        trainer.sampler.cursor = epoch_start
        partitions = _probe_partitions(trainer.reducer, size)
        local = {name: tensor for name, tensor in trainer.reducer.tensors.items() if partitions[name] == rank}
        stream = _XLStream(files, capture)
        with patch.object(trainer.optim, 'step', stream.wrap(trainer.optim.step, local)):
            row = trainer.update(lr=2e-4, accum=p.accum, progress=0.)
        if len(stream.steps) != 1:
            stream.errors.append(f'Expected one committed optimizer update, got {len(stream.steps)}')
        observed = _all_values({'batches': corpus.batches[:p.accum], 'cursor': trainer.sampler.cursor,
                                'epoch': trainer.sampler.epoch, 'errors': stream.errors,
                                'step': stream.steps[0] if stream.steps else None,
                                'mismatched': int(stream.mismatched), 'bytes': stream.nbytes,
                                'snapshot_sha256': stream.digest.hexdigest() if capture else None,
                                'comparison': {kind: {k: v.tolist() for k, v in layers.items()}
                                               for kind, layers in stream.compare.items()}}, size)
        observed_offsets = _interleave_offsets([item['batches'] for item in observed])
        result.update(loss=row['loss'], nll_sum=row['nll_sum'], count=row['count'], expected_offsets=offsets,
                      offsets=observed_offsets, cursor_before=epoch_start,
                      cursor_after=[item['cursor'] for item in observed], epoch=[item['epoch'] for item in observed],
                      optimizer=[item['step'] for item in observed], errors=[item['errors'] for item in observed],
                      initial_mismatched_elements=sum(item['mismatched'] for item in observed))
        elements = sum(tensor.numel() for tensor in trainer.reducer.tensors.values())
        sound = (row['count'] == 16 * SEQ and row['loss'] == row['nll_sum'] / row['count']
                 and not any(result['errors']) and observed_offsets == offsets
                 and result['cursor_after'] == [epoch_start + 16] * size and result['epoch'] == [1] * size
                 and all(item is not None and isclose(item['lr'], 2e-4, rel_tol=1e-7)
                         and isfinite(item['grad_norm']) for item in result['optimizer']))
        if capture:
            result['snapshot'] = [{k: item[k] for k in ('bytes', 'snapshot_sha256')} for item in observed]
            sound &= sum(item['bytes'] for item in observed) == 4 * elements
        else:
            comparison = _aggregate_comparison([item['comparison'] for item in observed])
            ref_step, step = baseline['optimizer'][0], result['optimizer'][0]
            norm_rel = abs(step['grad_norm'] - ref_step['grad_norm']) / max(ref_step['grad_norm'], 1e-30) if step else None
            clip_abs = abs(step['clip_coefficient'] - ref_step['clip_coefficient']) if step else None
            nll_abs = abs(result['loss'] - baseline['loss'])
            result.update(comparison=comparison, norm_relative_difference=norm_rel,
                          clip_absolute_difference=clip_abs, nll_absolute_difference=nll_abs)
            sound = (sound and result['initial_mismatched_elements'] == 0 and observed_offsets == baseline['offsets']
                     and nll_abs <= .005 and norm_rel <= .02 and clip_abs <= .02
                      and all(item['global']['relative_l2'] is not None and item['global']['relative_l2'] <= .03
                              and item['global']['elements'] == elements for item in comparison.values()))
        if sound and official:
            trainer.reducer.begin()  # release the step gradients before validation
            result['frozen_validation'] = _frozen_validation(trainer, stream.raw, partitions, rank, size, device)
            sound &= result['frozen_validation']['passed']
        result.update(passed=bool(sound), status='passed' if sound else 'failed_numerical')
        return result
    finally:
        if trainer is not None:
            trainer.close()


def ddp_rescreen_xl(device, rank, size, run, data):
    if data is None:
        raise ValueError('ddp_rescreen_xl requires --data with the official OWT corpus')
    payload = [None, None]
    if rank == 0:
        try:
            payload[0] = verify_manifest(data)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            payload[1] = f'{type(exc).__name__}: {exc}'
    dist.broadcast_object_list(payload, src=0)
    manifest, error = payload
    if error:
        raise ValueError(error)
    train, valid = (Corpus(data, split, manifest) for split in ('train', 'valid'))
    offsets = _epoch_offsets((len(train.ids) - 1) // SEQ, SEQ)
    p = replace(get_preset('xl'), local=1024, schedule='wsd_end')
    presets = [replace(p, microbatch=mb, accum=8 // mb, recompute=on, recompute_every=every)
               for mb in (1, 2) for on, every in ((True, 1), (True, 2), (False, 1))]
    configurations = []
    report = {'passed': False, 'seed': _SEED, 'lr': 2e-4, 'layouts': configurations}
    with ExitStack() as stack:
        files, error = [], None
        try:
            files = [stack.enter_context(TemporaryFile(dir=run, buffering=0)) for _ in range(3)]
        except OSError as exc:
            error = str(exc)
        errors = _all_values(error, size)
        if any(errors):
            raise OSError(f'Unable to open XL probe scratch: {errors}')

        def compare(preset, reference=None, *, official=False):
            return _layout_result(preset, train, valid, rank, size, device, files, offsets,
                                  baseline=reference, official=official)

        base = compare(presets[0], official=True)
        configurations.append(base)
        if 'frozen_validation' in base:
            report['frozen_validation'] = base['frozen_validation']
        if not base['passed']:
            return report
        for preset in presets[1:]:
            trial = compare(preset, base)
            configurations.append(trial)
            if trial['status'] == 'failed_numerical':
                self_check = compare(presets[0], base)
                report['failure_diagnostics'] = {'fixed_layout_self_comparison': self_check}
                if self_check['passed']:
                    for file in files:
                        file.seek(0)
                        file.truncate(0)
                    no_overlap = compare(replace(presets[0], overlap=False))
                    report['failure_diagnostics']['no_overlap_reference'] = no_overlap
                    if no_overlap['passed']:
                        report['failure_diagnostics']['no_overlap_failed_layout'] = compare(
                            replace(preset, overlap=False), no_overlap)
                return report
        report['passed'] = True
    return report
