import ast
import errno
import inspect
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from a3.export import export_submission
from a3.parallel.evaluate import _load_submission
from a3.parallel.workers import pipeline_parallelism_main, spawn_parallel, tensor_parallelism_main
from a3.tests.reference_models import result_arrays


def _data(task):
    g = torch.Generator().manual_seed(92)

    def rand(*shape):
        return torch.randn(shape, generator=g) / 4

    if task == 'pp':
        return {'x': rand(5, 7), **{f'linears.{i}.weight': rand(7, 7) for i in range(8)}}
    return {'x': rand(2, 5, 32), **{f'ln{i}.{t}': rand(32) for i in (1, 2) for t in ('weight', 'bias')},
            **{f'attn.{t}_proj.weight': rand(32, 32) for t in ('q', 'k', 'v', 'out')},
            'ffn.fc1.weight': rand(40, 32), 'ffn.fc2.weight': rand(32, 40)}


def _check_result_failures(rank, path, task, fn, data):
    if rank == 0:
        os.environ.pop('TPPP_RESULT_PATH', None)
    else:
        os.environ['TPPP_RESULT_PATH'] = str(path / f'{task}-rank-one.npz')
    with pytest.raises(ValueError, match='TPPP_RESULT_PATH must be set on rank 0'):
        fn(rank=rank, world_size=2, input=data, config=None)

    if rank == 0:
        os.environ['TPPP_RESULT_PATH'] = str(path / 'file-parent' / f'{task}.npz')
    with pytest.raises(OSError, match='file-parent'):
        fn(rank=rank, world_size=2, input=data, config=None)

    writes = 0
    original = np.lib.format.write_array

    def disk_full(stream, value, **kwargs):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError(errno.ENOSPC, 'injected disk full')
        original(stream, value, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        if rank == 0:
            os.environ['TPPP_RESULT_PATH'] = str(path / f'{task}-0.npz')
            patch.setattr(np.lib.format, 'write_array', disk_full)
        with pytest.raises(OSError, match='injected disk full') as caught:
            fn(rank=rank, world_size=2, input=data, config=None)
        assert caught.value.errno == errno.ENOSPC
    assert writes == (2 if rank == 0 else 0)


def _call_both_modes(index, path, submission):
    rank = 1 - index  # The process creation order is deliberately unrelated to rank.
    torch.set_num_threads(1)
    os.environ['A3_PARALLEL_BACKEND'] = 'gloo'
    os.environ['A3_COLLECTIVE_TIMEOUT'] = '15'
    path = Path(path)
    if submission is None:
        tp, pp = tensor_parallelism_main, pipeline_parallelism_main
    else:
        mod = _load_submission(submission)
        tp, pp = mod.tensor_parallelism_main, mod.pipeline_parallelism_main
    for task, fn, config in (
        ('tp', tp, {'B': 2, 'T': 5, 'd_model': 32, 'd_ff': 40, 'n_heads': 16}),
        ('pp', pp, {'B': 5, 'D': 7}),
    ):
        data = _data(task)
        for attempt, value in enumerate((float('nan'), float('inf'))):
            if rank == 0:
                os.environ['TPPP_RESULT_PATH'] = str(path / f'{task}-{attempt}.npz')
            else:
                os.environ.pop('TPPP_RESULT_PATH', None)
            data['out'] = torch.full_like(data['x'], value)
            for name in list(data):
                if name not in ('x', 'out') and not name.endswith('_grad'):
                    data[name + '_grad'] = torch.full_like(data[name], value)
            fn(rank=rank, world_size=2, input=data, config=None)
            if attempt == 0:
                _check_result_failures(rank, path, task, fn, data)
        os.environ['TPPP_RESULT_PATH'] = str(path / f'{task}-bench.npz')
        fn(rank=rank, world_size=2, input=None, config=config)


@pytest.mark.parametrize('exported', (False, True))
def test_abi_results_match_fp64_and_propagate_io_errors(tmp_path, exported):
    submission = None
    if exported:
        submission, _ = export_submission(group='wzhgjz', policy='ieee', out=tmp_path / 'dist/wzhgjz.py',
                                          row_chunks=2, overlap=True, row_overlap=True, pp_schedule='bw_priority',
                                          pp_dw_group=2, pp_dw_ordered=True, tp_pack_qkv=True, tp_sum_ffn_backward=True)
    (tmp_path / 'file-parent').write_text('not a directory', encoding='utf-8')
    args = (str(tmp_path), submission)
    if exported:
        spawn_parallel(_call_both_modes, args=args)
    else:
        mp.spawn(_call_both_modes, args=args, nprocs=2)
    for task in ('tp', 'pp'):
        expected, _ = result_arrays(task, _data(task))
        assert not (tmp_path / f'{task}-bench.npz').exists()
        assert not (tmp_path / f'{task}-rank-one.npz').exists()
        for attempt in range(2):
            with np.load(tmp_path / f'{task}-{attempt}.npz') as actual:
                assert set(actual) == set(expected)
                for name, value in expected.items():
                    assert actual[name].dtype == np.float32
                    np.testing.assert_allclose(actual[name], value.numpy(), rtol=2e-5,
                                               atol=1e-6 if task == 'tp' else 1e-8,
                                               err_msg=f'{task}/{name} attempt={attempt}')
    assert not list(tmp_path.glob('.*.part'))


def _record_gradients(worker, observed):
    def capture(*args, **kwargs):
        result = worker(*args, **kwargs)
        observed.update(result[2])
        return result

    return capture


def _compare_policy_modes(rank, control, mixed, run):
    torch.set_num_threads(1)
    os.environ['A3_PARALLEL_BACKEND'] = 'gloo'
    baseline, candidate = _load_submission(control), _load_submission(mixed)
    with baseline.parallel_group(rank, 2, 'gloo'):
        _compare_policy_calls(rank, baseline, candidate, run)


def _compare_policy_calls(rank, baseline, candidate, run):
    for task, workload, entry, config in (
        ('tp', 'tp_forward_backward', 'tensor_parallelism_main',
         {'B': 2, 'T': 5, 'd_model': 32, 'd_ff': 40, 'n_heads': 16}),
        ('pp', 'pp_forward_backward', 'pipeline_parallelism_main', {'B': 5, 'D': 7}),
    ):
        data = _data(task)
        for mode, given, shape in (('input', data, None), ('config', None, config)):
            results = []
            for label, module in (('control', baseline), ('mixed', candidate)):
                os.environ['TPPP_RESULT_PATH'] = str(Path(run) / f'{task}-{mode}-{label}.npz')
                original = getattr(module, workload)
                gradients = {}
                group = dist.group.WORLD
                setattr(module, workload, _record_gradients(original, gradients))
                getattr(module, entry)(rank=rank, world_size=2, input=given, config=shape)
                assert dist.is_initialized() and dist.group.WORLD is group
                setattr(module, workload, original)
                results.append(gradients)
            expected, actual = results
            assert expected.keys() == actual.keys()
            if task == 'tp':
                for name, grad in actual.items():
                    torch.testing.assert_close(grad, expected[name], rtol=0, atol=0)
            else:
                assert any(not torch.allclose(grad, expected[name]) for name, grad in actual.items()), mode


def test_split_policies_change_only_pp_gradients_in_both_abi_modes(tmp_path):
    control, _ = export_submission(group='unit', policy='ieee', out=tmp_path / 'control.py')
    mixed, _ = export_submission(group='unit', policy='ieee', pp_policy='int8_slicing1', out=tmp_path / 'mixed.py')
    spawn_parallel(_compare_policy_modes, args=(control, mixed, tmp_path))


@pytest.mark.parametrize('fn', (tensor_parallelism_main, pipeline_parallelism_main))
def test_abi_input_xor_config(fn):
    params = inspect.signature(fn).parameters
    assert list(params)[:4] == ['rank', 'world_size', 'input', 'config']
    if fn is pipeline_parallelism_main:
        assert params['num_micro_batches'].default == 4
    for rank in (0, 1):
        for data, config in ((None, None), ({'x': torch.ones(1)}, {'B': 1})):
            with pytest.raises(ValueError, match='Exactly one'):
                fn(rank=rank, world_size=2, input=data, config=config)


def test_bad_microbatch_count_never_enters_collectives():
    for rank in (0, 1):
        with pytest.raises(ValueError, match='microbatch'):
            pipeline_parallelism_main(rank=rank, world_size=2, input=None,
                                      config={'B': 5, 'D': 7}, num_micro_batches=0)


def test_single_file_import_and_dependency_boundary(tmp_path):
    target, _ = export_submission(group='wzhgjz', policy='ieee', out=tmp_path / 'wzhgjz.py')
    empty = tmp_path / 'empty'
    empty.mkdir()
    subprocess.run([sys.executable, '-I', '-c', '''
import importlib.util, inspect, sys
spec = importlib.util.spec_from_file_location('solitary', sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert 'a3' not in sys.modules
assert list(inspect.signature(module.tensor_parallelism_main).parameters) == ['rank','world_size','input','config']
assert inspect.signature(module.pipeline_parallelism_main).parameters['num_micro_batches'].default == 4
''', str(target)], cwd=empty, check=True)
    training = Path(__file__).resolve().parents[1] / 'train'
    banned = ('torch.nn.Module', 'torch.nn.Parameter', 'torch.nn.init', 'torch.nn.functional',
              'torch.nn.GELU', 'torch.nn.LayerNorm', 'torch.nn.Linear', 'torch.optim', 'torch.gelu',
              'torch.layer_norm', 'torch._C._nn.gelu', 'torch.scaled_dot_product_attention')
    for path in (target, *training.glob('*.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    aliases[alias.asname or alias.name.split('.')[0]] = alias.name
            elif isinstance(node, ast.ImportFrom):
                assert path != target or not node.level
                for alias in node.names:
                    aliases[alias.asname or alias.name] = f'{node.module}.{alias.name}'

        def resolve(node):
            if isinstance(node, ast.Name):
                return aliases.get(node.id, node.id)
            if isinstance(node, ast.Attribute):
                return f'{resolve(node.value)}.{node.attr}'
            return ''

        for node in ast.walk(tree):
            if isinstance(node, (ast.Name, ast.Attribute)):
                symbol = resolve(node)
                assert symbol != 'exec'
                assert not any(symbol == p or symbol.startswith(p + '.') for p in banned), (path, symbol)
        assert not any(value == p or value.startswith(p + '.') for value in aliases.values() for p in banned)
