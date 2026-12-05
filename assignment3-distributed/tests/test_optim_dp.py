from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import timedelta
import math
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from a3.presets import get_preset
from a3.train.distributed import GradientReducer
from a3.train.optim import Optimizer, _polar_direction


@dataclass
class _Record:
    tensor: torch.Tensor
    role: str = 'hidden'
    lr_scale: float = 1.0
    eps_scale: float = 1.0
    decay_scale: float = 1.0
    project_axis: int | None = None


def _leaf(xs):
    return torch.tensor(xs, dtype=torch.float32, requires_grad=True)


def _adam_ref(w, g, m, v, step, rate, clip_scale, *, eps=1e-8, decay=0.0, cautious=False, cwd=False):
    m = 0.9 * m + 0.1 * (g * clip_scale)
    v = 0.95 * v + 0.05 * (g * clip_scale)**2
    u = (m / (1 - 0.9**step)) / ((v / (1 - 0.95**step)).sqrt() + eps)
    if cautious:
        mask = u * g > 0
        u = torch.where(mask, u / max(mask.double().mean().item(), .01), 0.0)
    if cwd:
        return w - rate * u - rate * decay * torch.where(u * w >= 0, w, 0.0), m, v
    return (1 - rate * decay) * w - rate * u, m, v


def _oracle_state(params):
    weights = {name: p.tensor.detach().double() for name, p in params.items()}
    return {name: (p, torch.zeros_like(p), torch.zeros_like(p)) for name, p in weights.items()}


def test_adamw_bias_epsilon_roles_and_restore():
    preset = get_preset(tiny=True)
    params = {
        'hidden': _Record(_leaf([[0.2, -1.0], [3.0, -0.5]]), lr_scale=0.7, eps_scale=3, decay_scale=1.5),
        'readout': _Record(_leaf([[0.4, -1.2]]), 'readout'),
        'norm': _Record(_leaf([1.5, 0.8]), 'norm'),
        'gate': _Record(_leaf([[1.7, 0.2]]), 'gate'),
    }
    opt = Optimizer(params, preset)
    oracle = _oracle_state(params)
    ptrs = {name: p.tensor.data_ptr() for name, p in params.items()}
    lr, norm = torch.zeros(()), torch.zeros(())
    resumed = None
    for step, (rate, scale) in enumerate(((.031, 7.), (.012, .13), (.007, 2.), (.002, 0.)), 1):
        lr.fill_(rate)
        norm.fill_(scale)
        grads = {
            'hidden': torch.tensor([[step * 1e-8, .8], [-5 * step, .002]]),
            'readout': torch.tensor([[-3.0, 1.2 * step]]),
            'norm': torch.tensor([-1.0, .3]),
            'gate': torch.tensor([[.4, 0.0]]),
        }
        opt.step(grads, lr, norm)
        if resumed is not None:
            resumed.step(grads, lr, norm)
        for name, p in params.items():
            w, m, v = oracle[name]
            decay = 0.1 * p.decay_scale if name in ('hidden', 'readout') else 0.0
            oracle[name] = _adam_ref(w, grads[name].double(), m, v, step, rate * p.lr_scale,
                                     1 / max(scale, 1.), eps=1e-8 * p.eps_scale, decay=decay)
            w, m, v = oracle[name]
            torch.testing.assert_close(p.tensor, w.float(), rtol=2e-6, atol=1e-7)
            torch.testing.assert_close(opt.moments[name][0], m.float())
            torch.testing.assert_close(opt.moments[name][1], v.float())
            assert p.tensor.data_ptr() == ptrs[name] and p.tensor.is_leaf
            if resumed is not None:
                torch.testing.assert_close(resumed.params[name].tensor, p.tensor, rtol=0, atol=0)
        if step == 2:
            copies = {name: replace(p, tensor=p.tensor.detach().clone().requires_grad_()) for name, p in params.items()}
            resumed = Optimizer(copies, preset)
            step_ptr = resumed.step_count.data_ptr()
            moment_ptrs = {name: tuple(x.data_ptr() for x in states) for name, states in resumed.moments.items()}
            resumed.load_state_dict(deepcopy(opt.state_dict()))
    assert resumed.step_count.item() == 4 and resumed.step_count.data_ptr() == step_ptr
    assert moment_ptrs == {name: tuple(x.data_ptr() for x in states) for name, states in resumed.moments.items()}


def test_optimizer_rejects_invalid_update_before_touching_any_leaf():
    params = {'first': _Record(_leaf([1., -2.])), 'last': _Record(_leaf([[3., -4.]]))}
    opt = Optimizer(params, get_preset(tiny=True))
    grads = {name: torch.ones_like(record.tensor) for name, record in params.items()}
    opt.step(grads, .01, 1.)
    before_weights = {name: record.tensor.detach().clone() for name, record in params.items()}
    before = deepcopy(opt.state_dict())
    last = grads['last']
    invalid = (
        ({'first': grads['first']}, .01, 1., 1.),
        ({**grads, 'unowned': last}, .01, 1., 1.),
        ({**grads, 'last': last.flatten()}, .01, 1., 1.),
        ({**grads, 'last': last.double()}, .01, 1., 1.),
        ({**grads, 'last': last.to_sparse()}, .01, 1., 1.),
        ({**grads, 'last': torch.empty_like(last, device='meta')}, .01, 1., 1.),
        (grads, float('nan'), 1., 1.),
        (grads, .01, torch.tensor(float('inf')), 1.),
        (grads, .01, torch.tensor([1.]), 1.),
        (grads, .01, 1., -1.),
    )
    for bad_grads, lr, norm, clip in invalid:
        with pytest.raises(ValueError):
            opt.step(bad_grads, lr, norm, clip=clip)
        torch.testing.assert_close(opt.step_count, before['step'], rtol=0, atol=0)
        torch.testing.assert_close(opt.moments, before['moments'], rtol=0, atol=0)
        for name, record in params.items():
            torch.testing.assert_close(record.tensor, before_weights[name], rtol=0, atol=0)


@pytest.mark.parametrize('corruption', ['schema', 'owner', 'step_shape', 'step_dtype', 'negative_step',
                                        'moment_count', 'moment_shape', 'moment_dtype', 'moment_layout'])
def test_optimizer_checkpoint_validation_is_transactional(corruption):
    params = {'first': _Record(_leaf([1., -2.])), 'last': _Record(_leaf([[3., -4.]]))}
    opt = Optimizer(params, get_preset(tiny=True))
    opt.step({name: torch.ones_like(record.tensor) for name, record in params.items()}, .01, 1.)
    before = deepcopy(opt.state_dict())
    checkpoint = deepcopy(before)
    checkpoint['step'].fill_(17)
    checkpoint['moments']['first'][0].fill_(-9)
    if corruption == 'schema':
        del checkpoint['optimizer']
    elif corruption == 'owner':
        checkpoint['moments']['unowned'] = checkpoint['moments'].pop('last')
    elif corruption == 'step_shape':
        checkpoint['step'] = torch.tensor([17])
    elif corruption == 'step_dtype':
        checkpoint['step'] = torch.tensor(17.)
    elif corruption == 'negative_step':
        checkpoint['step'].fill_(-1)
    else:
        m, v = checkpoint['moments']['last']
        checkpoint['moments']['last'] = {
            'moment_count': (m,),
            'moment_shape': (m, v.flatten()),
            'moment_dtype': (m, v.double()),
            'moment_layout': (m, v.to_sparse()),
        }[corruption]
    for operation in (opt.validate_state_dict, opt.load_state_dict):
        with pytest.raises(ValueError):
            operation(checkpoint)
        torch.testing.assert_close(opt.step_count, before['step'], rtol=0, atol=0)
        torch.testing.assert_close(opt.moments, before['moments'], rtol=0, atol=0)


@pytest.mark.parametrize(('cautious', 'cwd'), [(True, False), (False, True), (True, True)])
def test_cautious_logical_matrix_masks(cautious, cwd):
    preset = replace(get_preset(tiny=True), cautious=cautious, cwd=cwd)
    params = {'mixed': _Record(_leaf([[2., -3., 5., -7.]])), 'reject': _Record(_leaf([[1., -1.]])),
              'floor': _Record(_leaf([[1.] * 101]))}
    opt = Optimizer(params, preset)
    oracle = _oracle_state(params)
    history = (
        {'mixed': torch.tensor([[9., 9., -6., 0.]]), 'reject': torch.tensor([[4., -4.]]), 'floor': torch.ones((1, 101))},
        {'mixed': torch.tensor([[1., -1., -1., 0.]]), 'reject': torch.tensor([[-1., 1.]]),
         'floor': torch.tensor([[1.] + [-.001] * 100])},
    )
    for step, (grads, lr) in enumerate(zip(history, (0., .01), strict=True), 1):
        opt.step(grads, lr, 0.)
        for name, p in params.items():
            oracle[name] = _adam_ref(oracle[name][0], grads[name].double(), *oracle[name][1:], step, lr, 1.,
                                     decay=.1, cautious=cautious, cwd=cwd)
            torch.testing.assert_close(p.tensor, oracle[name][0].float(), atol=3e-7, rtol=2e-6)


def _a100_pair():
    if torch.cuda.device_count() != 2 or any(torch.cuda.get_device_capability(i) != (8, 0) for i in range(2)):
        pytest.fail('Requires exactly two allocated SM80 devices')


_GPU = pytest.mark.skipif(os.environ.get('A3_GPU_TESTS') != '1', reason='requires explicitly allocated A100 devices')


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda:0', marks=_GPU)])
@pytest.mark.parametrize('cautious', [False, True])
def test_tiny_signed_updates_match_float64_product_reference(device, cautious):
    if device == 'cuda:0':
        _a100_pair()
    preset = replace(get_preset(tiny=True), cautious=cautious, cwd=True)
    params = {
        'vector': _Record(torch.zeros(3, device=device, requires_grad=True)),
        'matrix': _Record(torch.tensor([[2e-24, 2e-24, 2e-24, 0.]], device=device, requires_grad=True),
                          eps_scale=1e8),
    }
    history = (
        {'vector': [1e-30, -1e-30, 0.], 'matrix': [[-1e-24, 1e-24, 0., 1e-24]]},
        {'vector': [1e-31, 1e-31, 0.], 'matrix': [[1e-25, -1e-25, 0., -1e-25]]},
    )
    opt, oracle = Optimizer(params, preset), _oracle_state(params)
    for step, values in enumerate(history, 1):
        grads = {name: torch.tensor(value, device=device) for name, value in values.items()}
        opt.step(grads, .5, 0.)
        for name, record in params.items():
            w, m, v = oracle[name]
            oracle[name] = _adam_ref(w, grads[name].double(), m, v, step, .5, 1.,
                                     eps=1e-8 * record.eps_scale, decay=.1 if name == 'matrix' else 0.,
                                     cautious=cautious, cwd=True)
            torch.testing.assert_close(record.tensor, oracle[name][0].float(), atol=0, rtol=3e-6)


@pytest.mark.parametrize('axis', [0, 1])
def test_ngpt_projection_axis_and_no_decay(axis):
    w = torch.tensor([[.1, 1., 1.4], [-1.1, -.3, .5]])
    w = w / torch.linalg.vector_norm(w, dim=axis, keepdim=True)
    params = {'matrix': _Record(w.requires_grad_(), decay_scale=9., project_axis=axis)}
    opt = Optimizer(params, replace(get_preset(tiny=True), variant='ngpt'))
    g = torch.tensor([[.1, -.8, .3], [.5, -.25, -.2]])
    ref, _, _ = _adam_ref(w.detach().double(), g.double(), torch.zeros_like(w, dtype=torch.float64),
                         torch.zeros_like(w, dtype=torch.float64), 1, .2, 1.)
    ref = ref / torch.linalg.vector_norm(ref, dim=axis, keepdim=True)
    opt.step({'matrix': g}, .2, 0.)
    torch.testing.assert_close(w, ref.float())


def test_ngpt_projection_keeps_extreme_directions_and_true_zero():
    w = _leaf([[1e20, 1e20], [1e-30, -1e-30], [0., 0.]])
    opt = Optimizer({'matrix': _Record(w, project_axis=1)}, replace(get_preset(tiny=True), variant='ngpt'))
    opt.step({'matrix': torch.zeros_like(w)}, 0., 0.)
    d = math.sqrt(.5)
    torch.testing.assert_close(w, torch.tensor([[d, d], [d, -d], [0., 0.]]))


def _diagonal_polynomial(matrix, method):
    # Elementwise BF16 oracle for a rectangular diagonal matrix. Quantization
    # after each operation is significant for the mixed-sign Polar quintics.
    s = matrix.diagonal().to(torch.bfloat16)
    if method == 'muon':
        s = s / (torch.linalg.vector_norm(s) + 1e-7)
        coeffs = [(3.4445, -4.775, 2.0315)] * 5
    else:
        s = s / (1.01 * torch.linalg.vector_norm(s) + 1e-7)
        coeffs = [(8.28721201814563, -23.595886519098837, 17.300387312530933),
                  (4.107059111542203, -2.9478499167379106, .5448431082926601),
                  (3.9486908534822946, -2.908902115962949, .5518191394370137),
                  (3.3184196573706015, -2.488488024314874, .51004894012372),
                  (2.300652019954817, -1.6689039845747493, .4188073119525673)][:int(method[-1])]
        coeffs = [(a / 1.01, b / 1.01**3, c / 1.01**5) for a, b, c in coeffs]
    for a, b, c in coeffs:
        gram = s * s
        s = a * s + (b * gram + (c * gram) * gram) * s
    out = torch.zeros_like(matrix)
    out.diagonal().copy_(s.float() * (.2 * math.sqrt(max(matrix.shape))))
    return out


@pytest.mark.parametrize('method', ['muon', 'polar3', 'polar4', 'polar5'])
def test_whole_matrix_polar_prefix_and_auxiliary_adam(method):
    matrix = torch.tensor([[.9, 0., 0.], [0., .3, 0.], [0., 0., -.06], [0., 0., 0.]])
    expected = _diagonal_polynomial(matrix, method)
    direction = _polar_direction(matrix, method)
    torch.testing.assert_close(direction, expected, atol=0, rtol=0)
    torch.testing.assert_close(_polar_direction(matrix.T, method), direction.T, atol=0, rtol=0)
    torch.testing.assert_close(_polar_direction(torch.zeros_like(matrix), method), torch.zeros_like(matrix), atol=0, rtol=0)
    preset = replace(get_preset(tiny=True), optimizer=method)
    params = {'hidden': _Record(torch.zeros_like(matrix).requires_grad_()), 'readout': _Record(_leaf([[0.]]), 'readout')}
    opt = Optimizer(params, preset)
    opt.step({'hidden': matrix, 'readout': torch.tensor([[.5]])}, preset.lr, 0.)
    actual = params['hidden'].tensor.detach()
    torch.testing.assert_close(actual, -0.02 * _diagonal_polynomial(.1 * matrix, method), atol=2e-7, rtol=2e-6)
    torch.testing.assert_close(params['readout'].tensor.detach(), torch.tensor([[-preset.lr]]))


@pytest.mark.parametrize('aux_factor,matrix_factor', [(0.5, 1.), (2., 1.), (1., 2.)])
def test_muon_and_auxiliary_peaks_vary_independently(aux_factor, matrix_factor):
    base = get_preset(tiny=True)
    preset = replace(base, optimizer='muon', lr=base.lr * aux_factor, muon_lr=.02 * matrix_factor)
    params = {'hidden': _Record(_leaf([[0., 0.], [0., 0.]])),
              'readout': _Record(_leaf([[0.]]), role='readout')}
    grad = torch.tensor([[.25, 0.], [0., .75]])
    opt = Optimizer(params, preset)
    opt.step({'hidden': grad, 'readout': torch.tensor([[.5]])}, .5 * preset.lr, 0.)
    want = -.01 * matrix_factor * _diagonal_polynomial(.1 * grad, 'muon')
    torch.testing.assert_close(params['hidden'].tensor, want)
    torch.testing.assert_close(params['readout'].tensor, torch.tensor([[-.5 * base.lr * aux_factor]]))


def test_hybrid_cautious_masks_auxiliary_adam_but_not_muon():
    p = replace(get_preset(tiny=True), optimizer='muon', cautious=True)
    initial = {'hidden': _Record(_leaf([[0., 0.], [0., 0.]])),
               'embedding': _Record(_leaf([[0., 0.]]), 'embedding'),
               'readout': _Record(_leaf([[0., 0.]]), 'readout'),
               'gain': _Record(_leaf([0., 0.]))}
    ordinary = {k: replace(v, tensor=_leaf(v.tensor.detach().tolist())) for k, v in initial.items()}
    a, b = Optimizer(initial, p), Optimizer(ordinary, replace(p, cautious=False))
    for gradient in (.5, -.01):
        grads = {k: torch.full_like(v.tensor, gradient) for k, v in initial.items()}
        a.step(grads, p.lr, 0.)
        b.step(grads, p.lr, 0.)
    torch.testing.assert_close(initial['hidden'].tensor, ordinary['hidden'].tensor, rtol=0, atol=0)
    for name in ('embedding', 'readout', 'gain'):
        # Momentum still points against the current gradient, so only the
        # Adam direction is masked. Readout retains its normal weight decay.
        decay = 1 - p.lr * .1 if name == 'readout' else 1.
        torch.testing.assert_close(initial[name].tensor, torch.full_like(initial[name].tensor, -p.lr * decay))
        assert not torch.equal(initial[name].tensor, ordinary[name].tensor)


def _dp_params():
    return {name: _Record(torch.linspace(-.9 + i / 7, 1.6, rows * 2).reshape(rows, 2).requires_grad_())
            for i, (name, rows) in enumerate((('z_tie', 2), ('shared', 3), ('dead', 2), ('a_tie', 2), ('north', 3)))}


def _local_loss(w, rank, microbatch, step):
    s = w['shared']
    # Two uses of the same leaf, including a second path through its alias.
    loss = ((rank + 1.3) * s + (2 + microbatch + step) * w['shared.alias'].square()).sum()
    if rank == 0 and microbatch == 0:
        loss = loss + w['z_tie'].sin().sum()
    if rank == microbatch % 2:
        loss = loss + w['a_tie'].square().sum()
    if rank == 1 and microbatch == 2:
        loss = loss + ((1.5 + step) * w['north']).sum()
    return loss


def _serial_step(oracle, step, count, lr):
    w = {name: states[0].detach().requires_grad_() for name, states in oracle.items()}
    w['shared.alias'] = w['shared']
    loss = sum(_local_loss(w, rank, micro, step) for rank in range(2) for micro in range(3)) / count
    g = torch.autograd.grad(loss, tuple(w[name] for name in oracle), allow_unused=True)
    g = {name: grad if grad is not None else torch.zeros_like(w[name]) for name, grad in zip(oracle, g, strict=True)}
    norm = math.sqrt(sum(grad.square().sum().item() for grad in g.values()))
    result = {name: _adam_ref(w[name].detach(), grad, *oracle[name][1:], step, lr, 1 / max(norm, 1), decay=.1)
              for name, grad in g.items()}
    return g, norm, result


def _check_dp_rank(rank, store_path):
    torch.set_num_threads(1)
    store = dist.FileStore(store_path, 2)
    dist.init_process_group('gloo', store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        for sharded, overlap in ((False, True), (True, True), (True, False)):
            params = _dp_params()
            oracle = _oracle_state(params)
            params['shared.alias'] = params['shared']
            tensors = {name: p.tensor for name, p in params.items()}
            pointers = {name: p.data_ptr() for name, p in tensors.items()}
            reducer = GradientReducer(params, sharded=sharded, overlap=overlap, bucket_bytes=24)
            try:
                assert reducer.backend == ('gloo_owner_reduce_broadcast' if sharded else 'gloo_all_reduce')
                owned = (('z_tie', 'a_tie', 'north') if rank == 0 else ('shared', 'dead')) if sharded else tuple(oracle)
                assert tuple(reducer.owned) == owned
                opt = Optimizer(reducer.owned, get_preset(tiny=True))
                count = torch.tensor(19)
                for step, target_count in enumerate((19, 27), 1):
                    count.fill_(target_count)
                    lr = .04 / step
                    want_grads, want_norm, oracle = _serial_step(oracle, step, target_count, lr)
                    reducer.begin()
                    for micro in range(3):
                        if micro == 2:
                            reducer.final_microbatch()
                        _local_loss(tensors, rank, micro, step).backward()
                    grads, norm = reducer.finish(count)
                    assert tuple(grads) == owned
                    for name, grad in grads.items():
                        torch.testing.assert_close(grad, want_grads[name].float(), atol=2e-7, rtol=2e-6)
                    torch.testing.assert_close(norm, torch.tensor(want_norm))
                    assert tensors['dead'].grad is None
                    opt.step(grads, lr, norm)
                    reducer.gather_parameters()
                    for name, (want_weight, _, _) in oracle.items():
                        assert tensors[name].data_ptr() == pointers[name]
                        torch.testing.assert_close(tensors[name], want_weight.float(), atol=2e-7, rtol=2e-6)
            finally:
                reducer.close()
    finally:
        dist.destroy_process_group()
        del store


def test_two_rank_accumulation_with_gloo_file_store(tmp_path):
    mp.spawn(_check_dp_rank, args=(str(tmp_path / 'optim-store'),), nprocs=2)


def test_serial_norm_uses_float64_sum_and_replay_keeps_grad_address():
    p = _leaf([7., 8.])
    r = GradientReducer({'a': _Record(p)}, sharded=True)
    r.begin()
    r.final_microbatch()
    (p * 2e20).sum().backward()
    ptr = p.grad.data_ptr()
    denom = torch.tensor(2)
    g, norm = r.finish(denom)
    torch.testing.assert_close(norm, torch.tensor(math.sqrt(2) * 1e20))
    torch.testing.assert_close(g['a'], torch.full_like(p, 1e20))
    assert p.grad.data_ptr() == ptr == g['a'].data_ptr()
    # Static graph replay writes new local gradients into the same buffers.
    p.grad.fill_(12.)
    denom.fill_(3)
    g, norm = r.finish(denom)
    torch.testing.assert_close(norm, torch.tensor(math.sqrt(32)))
    torch.testing.assert_close(g['a'], torch.full_like(p, 4.))
    r.close()


@pytest.mark.parametrize('denominator', [0, -.5, float('nan'), float('inf'), -float('inf'),
                                         torch.tensor(0), torch.tensor(float('nan')),
                                         torch.tensor(float('inf')), torch.tensor([2., 3.])])
def test_invalid_denominator_leaves_fresh_gradients_unchanged(denominator):
    p = _leaf([0., 0.])
    r = GradientReducer({'a': _Record(p)})
    p.grad = torch.tensor([4., -6.])
    ptr = p.grad.data_ptr()
    with pytest.raises(ValueError, match='finite positive scalar'):
        r.finish(denominator)
    torch.testing.assert_close(p.grad, torch.tensor([4., -6.]))
    grads, norm = r.finish(2)
    assert grads['a'].data_ptr() == ptr
    torch.testing.assert_close(grads['a'], torch.tensor([2., -3.]))
    torch.testing.assert_close(norm, torch.tensor(math.sqrt(13.)))
    r.close()


def test_normalization_only_reports_overflow_for_a_result_out_of_range():
    p = _leaf([0., 0.])
    r = GradientReducer({'a': _Record(p)})
    p.grad = torch.tensor([1e-30, 0.])
    _, norm = r.finish(torch.tensor(1e-50, dtype=torch.float64))
    torch.testing.assert_close(p.grad, torch.tensor([1e20, 0.]))
    torch.testing.assert_close(norm, torch.tensor(1e20))
    p.grad.fill_(torch.finfo(torch.float32).max)
    _, norm = r.finish(1)
    assert norm.item() == math.inf
    r.close()


def _check_nccl_large_norm(rank, store_path):
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    store = dist.FileStore(store_path, 2)
    dist.init_process_group('nccl', store=store, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        for sharded in (False, True):
            params = {'a': _Record(torch.zeros(2, 2, device=device).T.requires_grad_()),
                      'b': _Record(torch.zeros((), device=device, requires_grad=True))}
            reducer = GradientReducer(params, sharded=sharded, overlap=False, bucket_bytes=16)
            try:
                reducer.begin()
                a = torch.tensor([[1e20, 0.], [0., 0.]], device=device)
                b = torch.tensor(1e20, device=device)
                ((params['a'].tensor * a).sum() + params['b'].tensor * b).backward()
                ptr = params['a'].tensor.grad.data_ptr()
                with pytest.raises(ValueError, match='finite positive scalar'):
                    reducer.finish(torch.zeros((), device=device))
                assert params['a'].tensor.grad.data_ptr() == ptr
                torch.testing.assert_close(params['a'].tensor.grad, a)
                grads, norm = reducer.finish(2)
                torch.testing.assert_close(norm.cpu(), torch.tensor(math.sqrt(2) * 1e20))
                opt = Optimizer(reducer.owned, get_preset(tiny=True))
                opt.step(grads, .01, norm)
                for name, (m, v) in opt.moments.items():
                    gold = (a if name == 'a' else b).gt(0).float() * math.sqrt(.5)
                    torch.testing.assert_close(m, .1 * gold)
                    torch.testing.assert_close(v, .05 * gold.square())
            finally:
                reducer.close()
    finally:
        dist.destroy_process_group()


@_GPU
def test_nccl_large_fp32_gradients_keep_finite_norm_when_sharded(tmp_path):
    _a100_pair()
    mp.spawn(_check_nccl_large_norm, args=(str(tmp_path / 'large-norm-store'),), nprocs=2)


@_GPU
def test_norm_capture_reduces_fresh_gradients_in_same_storage():
    _a100_pair()
    device = torch.device('cuda', 0)
    p = torch.zeros(1025, device=device, requires_grad=True)
    p.grad = torch.zeros_like(p)
    reducer = GradientReducer({'weight': _Record(p)})
    try:
        reducer.warmup()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            grads, norm = reducer.finish(2)
        for value, expected in ((4., math.sqrt(1025) * 2.), (2e20, math.sqrt(1025) * 1e20)):
            p.grad.fill_(value)
            graph.replay()
            assert grads['weight'].data_ptr() == p.grad.data_ptr()
            torch.testing.assert_close(p.grad, torch.full_like(p, value / 2))
            torch.testing.assert_close(norm.cpu(), torch.tensor(expected))
    finally:
        reducer.close()


@_GPU
@pytest.mark.parametrize('cautious', [False, True])
def test_fused_adam_graph_uses_fresh_device_scalars_and_moments(cautious):
    _a100_pair()
    device = torch.device('cuda', 0)
    base = torch.linspace(-1.7, 1.3, 579).reshape(3, 193)
    preset = replace(get_preset(tiny=True), cwd=True, cautious=cautious)
    w = base.to(device).requires_grad_()
    opt = Optimizer({'matrix': _Record(w, lr_scale=.7, eps_scale=2., decay_scale=1.4)}, preset)
    g = torch.zeros_like(w)
    lr, norm = torch.zeros((), device=device), torch.zeros((), device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        opt.warmup()
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        opt.step({'matrix': g}, lr, norm)
    ref = (base.double(), torch.zeros_like(base, dtype=torch.float64), torch.zeros_like(base, dtype=torch.float64))
    for step, (rate, norm_val) in enumerate(((.07, 2.5), (.015, .4), (.031, 5.1)), 1):
        grad = torch.cos(2.7 * step * base) * step
        lr.fill_(rate)
        norm.fill_(norm_val)
        g.copy_(grad)
        graph.replay()
        ref = _adam_ref(ref[0], grad.double(), *ref[1:], step, .7 * rate, 1. / max(norm_val, 1.),
                        eps=2e-8, decay=.14, cwd=True, cautious=cautious)
        torch.testing.assert_close(w.cpu(), ref[0].float(), atol=6e-7, rtol=3e-6)
    assert opt.step_count.item() == 3
