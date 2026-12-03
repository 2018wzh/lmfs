import ast
import hashlib
import os
import re
import tempfile
from pathlib import Path

from .assets import atomic_json, sha256
from .parallel.precision import FLOAT_GEMMS, projection_roles

PARALLEL_SOURCES = ('precision', 'math_ops', 'gemm_kernels', 'int8_gemm', 'ozaki2',
                    'attention_kernels', 'kernels', 'ipc', 'tp', 'pp', 'workers')


def _inline_module(path, settings):
    source = path.read_text(encoding='utf-8')
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source, filename=str(path))
    changes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            if node.level != 1 or node.module not in PARALLEL_SOURCES:
                raise ValueError(f'{path}:{node.lineno}: cannot remove unresolved project import')
            if any(alias.asname is not None or alias.name == '*' for alias in node.names):
                raise ValueError(f'{path}:{node.lineno}: inlining requires direct imports')
            changes[node.lineno - 1] = (node.end_lineno, '')
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in settings:
                changes[node.lineno - 1] = (node.end_lineno, f'{name} = {settings[name]!r}\n')
    for start, (end, replacement) in sorted(changes.items(), reverse=True):
        lines[start:end] = [replacement] if replacement else []
    return ''.join(lines).rstrip()


def export_submission(*, group, policy, out, row_chunks=1, overlap=False, pp_schedule='1f1b',
                      gelu_epilogue=False, dgelu_layout=False, graph=False, row_backend='nccl'):
    if not re.fullmatch('[A-Za-z0-9_]+', group):
        raise ValueError('Invalid group name')
    roles = projection_roles(policy)
    if gelu_epilogue and roles['forward'] not in FLOAT_GEMMS:
        raise ValueError('Fused GeLU epilogue requires a floating-point forward GEMM')
    if row_chunks not in (1, 2, 4) or pp_schedule not in ('gpipe', '1f1b', 'bw_priority'):
        raise ValueError('Invalid frozen parallel policy')
    if row_backend not in ('nccl', 'ipc', 'auto'):
        raise ValueError('Invalid TP row backend')
    src = Path(__file__).resolve().parent / 'parallel'
    settings = {
        'FROZEN_POLICY': policy, 'FROZEN_ROW_CHUNKS': row_chunks, 'FROZEN_OVERLAP': overlap,
        'FROZEN_PP_SCHEDULE': pp_schedule, 'FROZEN_GELU_EPILOGUE': gelu_epilogue,
        'FROZEN_DGELU_LAYOUT': dgelu_layout, 'FROZEN_GRAPH': graph,
        'FROZEN_ROW_BACKEND': row_backend,
    }
    src_hash = {name: sha256(src / f'{name}.py') for name in PARALLEL_SOURCES}
    cuda_source = src / 'ipc_sum.cu'
    src_hash['ipc_sum.cu'] = sha256(cuda_source)
    payload = [f'# Self-contained CS336 Assignment 3 submission for {group}.']
    inlining = {**settings, 'IPC_CUDA_SOURCE': cuda_source.read_text(encoding='utf-8')}
    payload.extend(_inline_module(src / f'{name}.py', inlining) for name in PARALLEL_SOURCES)
    code = '\n\n'.join(payload) + '\n'
    compile(code, str(out), 'exec')
    raw = code.encode('utf-8')
    expected = hashlib.sha256(raw).hexdigest()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=out.parent, prefix=f'.{out.name}.', suffix='.part')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        if sha256(temp) != expected:
            raise IOError(f'Write verification failed: {out}')
        os.replace(temp, out)
    finally:
        Path(temp).unlink(missing_ok=True)
    atomic_json(out.with_suffix('.manifest.json'), {'group': group, 'file': out.name, 'sha256': expected,
                                                    'sources': src_hash, 'settings': settings})
    return out, expected
