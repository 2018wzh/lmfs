import ast
import importlib.util
import inspect
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from a3.export import export_submission
from a3.parallel.workers import pipeline_parallelism_main, tensor_parallelism_main


def _data(task):
    g = torch.Generator().manual_seed(92)

    def rand(*shape):
        return torch.randn(shape, generator=g) / 4

    if task == 'pp':
        return {'x': rand(5, 7), **{f'linears.{i}.weight': rand(7, 7) for i in range(8)}}
    return {'x': rand(2, 5, 32), **{f'ln{i}.{t}': rand(32) for i in (1, 2) for t in ('weight', 'bias')},
            **{f'attn.{t}_proj.weight': rand(32, 32) for t in ('q', 'k', 'v', 'out')},
            'ffn.fc1.weight': rand(40, 32), 'ffn.fc2.weight': rand(32, 40)}


def _call_both_modes(rank, path, submission):
    torch.set_num_threads(1)
    os.environ['A3_PARALLEL_BACKEND'] = 'gloo'
    path = Path(path)
    if submission is None:
        tp, pp = tensor_parallelism_main, pipeline_parallelism_main
    else:
        spec = importlib.util.spec_from_file_location('submitted', submission)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        tp, pp = mod.tensor_parallelism_main, mod.pipeline_parallelism_main
    for task, fn, config in (
        ('tp', tp, {'B': 2, 'T': 5, 'd_model': 32, 'd_ff': 40, 'n_heads': 16}),
        ('pp', pp, {'B': 5, 'D': 7}),
    ):
        data = _data(task)
        for attempt, value in enumerate((float('nan'), float('inf'))):
            os.environ['TPPP_RESULT_PATH'] = str(path / f'{task}-{attempt}.npz')
            data['out'] = torch.full_like(data['x'], value)
            for name in list(data):
                if name not in ('x', 'out') and not name.endswith('_grad'):
                    data[name + '_grad'] = torch.full_like(data[name], value)
            fn(rank=rank, world_size=2, input=data, config=None)
        os.environ['TPPP_RESULT_PATH'] = str(path / f'{task}-bench.npz')
        fn(rank=rank, world_size=2, input=None, config=config)


@pytest.mark.parametrize('exported', (False, True))
def test_keyword_modes_ignore_reference_outputs(tmp_path, exported):
    submission = None
    if exported:
        submission, _ = export_submission(group='wzhgjz', policy='ieee', out=tmp_path / 'dist/wzhgjz.py',
                                          row_chunks=2, overlap=True, pp_schedule='bw_priority')
    mp.spawn(_call_both_modes, args=(str(tmp_path), submission), nprocs=2)
    for task in ('tp', 'pp'):
        expected = {'out', *(k + '_grad' for k in _data(task) if k != 'x')}
        assert not (tmp_path / f'{task}-bench.npz').exists()
        with np.load(tmp_path / f'{task}-0.npz') as a, np.load(tmp_path / f'{task}-1.npz') as b:
            assert set(a) == set(b) == expected
            for key in expected:
                assert a[key].dtype == np.float32 and np.isfinite(a[key]).all()
                np.testing.assert_array_equal(a[key], b[key])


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


def test_bad_input_never_enters_collectives(monkeypatch):
    monkeypatch.delenv('TPPP_RESULT_PATH', raising=False)
    for rank in (0, 1):
        with pytest.raises(ValueError, match='TPPP_RESULT_PATH'):
            tensor_parallelism_main(rank=rank, world_size=2, input=_data('tp'), config=None)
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
    training = Path(__file__).resolve().parents[1] / 'a3' / 'train'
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
