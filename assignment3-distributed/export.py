import ast
import hashlib
import json
import os
import re
import tempfile
import shutil
from contextlib import contextmanager
from pathlib import Path

from .assets import atomic_json, sha256
from .parallel.precision import FLOAT_GEMMS, projection_roles

PARALLEL_SOURCES = ('precision', 'math_ops', 'gemm_kernels', 'int8_gemm', 'ozaki2',
                    'attention_kernels', 'kernels', 'ipc', 'tp', 'pp', 'workers')


def _inline_module(path, raw, settings):
    source = raw.decode('utf-8')
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source, filename=str(path))
    changes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            if not (node.level == 1 and node.module in PARALLEL_SOURCES
                    or node.level == 2 and node.module == 'segments'):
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


@contextmanager
def _output_lock(out):
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(out.resolve())))).hexdigest()
    lock = Path(tempfile.gettempdir()) / f'a3-export-{key}.lock'
    with lock.open('a+b') as f:
        f.seek(0)
        if os.name == 'nt':
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _write_code(path, data):
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _verify_pair(code, manifest):
    record = json.loads(manifest.read_text(encoding='utf-8'))
    if record.get('file') != code.name or record.get('sha256') != sha256(code):
        raise ValueError(f'Submission and manifest do not match: {code}')
    return record


def _replace_pair(out, raw, manifest_record):
    manifest = out.with_suffix('.manifest.json')
    with _output_lock(out), tempfile.TemporaryDirectory(dir=out.parent, prefix=f'.{out.name}.') as work:
        work = Path(work)
        pending_code, pending_manifest = work / out.name, work / manifest.name
        _write_code(pending_code, raw)
        atomic_json(pending_manifest, manifest_record)
        _verify_pair(pending_code, pending_manifest)
        targets = (out, manifest)
        prior = {}
        for target in targets:
            if target.exists():
                old = work / f'{target.name}.previous'
                shutil.copyfile(target, old)
                prior[target] = old
        published = []
        try:
            for pending, target in zip((pending_code, pending_manifest), targets, strict=True):
                os.replace(pending, target)
                published.append(target)
        except OSError as exc:
            try:
                for target in reversed(published):
                    if target in prior:
                        os.replace(prior[target], target)
                    else:
                        target.unlink()
            except OSError as rollback:
                raise OSError(f'Submission publication and rollback failed for {out}: {rollback}') from exc
            raise


def verified_submission(path, *, optional_manifest=False):
    """Resolve immutable publication pointers or verify a direct submission pair."""
    path = Path(path).resolve()
    if path.suffix == '.json':
        pointer = json.loads(path.read_text(encoding='utf-8'))
        code, manifest = (pointer[k] for k in ('file', 'manifest'))
        if any(not isinstance(name, str) or Path(name).name != name for name in (code, manifest)):
            raise ValueError(f'Invalid submission publication: {path}')
        code, manifest = path.with_name(code), path.with_name(manifest)
        record = _verify_pair(code, manifest)
        if record['sha256'] != pointer.get('sha256') or sha256(manifest) != pointer.get('manifest_sha256'):
            raise ValueError(f'Submission publication changed: {path}')
        return code, record['sha256']
    manifest = path.with_suffix('.manifest.json')
    if optional_manifest and not manifest.exists():
        return path, sha256(path)
    return path, _verify_pair(path, manifest)['sha256']


def publish_submission(directory, **options):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    out, digest = export_submission(out=directory / 'submission.py', **options)
    manifest = out.with_suffix('.manifest.json')
    verified_submission(out)
    pointer = directory / 'current.json'
    atomic_json(pointer, {'file': out.name, 'sha256': digest, 'manifest': manifest.name,
                          'manifest_sha256': sha256(manifest)})
    return pointer, digest


def export_submission(*, group, policy, out, pp_policy=None, row_chunks=1, overlap=False, pp_schedule='1f1b',
                      gelu_epilogue=False, dgelu_layout=False, graph=False, row_backend='nccl', row_overlap=False,
                      pp_dw_group=1, pp_dw_ordered=False, tp_pack_qkv=False, tp_sum_ffn_backward=False):
    if not re.fullmatch('[A-Za-z0-9_]+', group):
        raise ValueError('Invalid group name')
    pp_policy = policy if pp_policy is None else pp_policy
    tp_roles, pp_roles = projection_roles(policy), projection_roles(pp_policy)
    if gelu_epilogue and any(roles['forward'] not in FLOAT_GEMMS for roles in (tp_roles, pp_roles)):
        raise ValueError('Fused GeLU epilogue requires a floating-point forward GEMM')
    if row_chunks not in (1, 2, 4) or pp_schedule not in ('gpipe', '1f1b', 'bw_priority'):
        raise ValueError('Invalid frozen parallel policy')
    if row_backend not in ('nccl', 'ipc', 'auto'):
        raise ValueError('Invalid TP row backend')
    if row_overlap and (row_backend != 'nccl' or row_chunks == 1):
        raise ValueError('TP row overlap requires the nccl row backend and more than one row chunk')
    if type(pp_dw_group) is not int or pp_dw_group not in (1, 2, 4, 8, 16, 32):
        raise ValueError('PP dW group must be 1, 2, 4, 8, 16 or 32')
    if pp_dw_group > 1 and pp_schedule != 'bw_priority':
        raise ValueError('PP dW grouping requires bw_priority')
    if pp_dw_ordered and (pp_dw_group == 1 or pp_roles['dw'] != 'ieee'):
        raise ValueError('Ordered PP dW requires grouping and IEEE dW')
    src = Path(__file__).resolve().parent / 'parallel'
    settings = {
        'FROZEN_POLICY': policy, 'FROZEN_PP_POLICY': pp_policy,
        'FROZEN_ROW_CHUNKS': row_chunks, 'FROZEN_OVERLAP': overlap, 'FROZEN_ROW_OVERLAP': row_overlap,
        'FROZEN_PP_SCHEDULE': pp_schedule, 'FROZEN_GELU_EPILOGUE': gelu_epilogue,
        'FROZEN_DGELU_LAYOUT': dgelu_layout, 'FROZEN_GRAPH': graph,
        'FROZEN_ROW_BACKEND': row_backend,
        'FROZEN_PP_DW_GROUP': pp_dw_group, 'FROZEN_PP_DW_ORDERED': pp_dw_ordered,
        'FROZEN_TP_PACK_QKV': tp_pack_qkv, 'FROZEN_TP_SUM_FFN_BACKWARD': tp_sum_ffn_backward,
    }
    sources = {'segments': src.parent / 'segments.py',
               **{name: src / f'{name}.py' for name in PARALLEL_SOURCES}}
    snapshots = {name: path.read_bytes() for name, path in sources.items()}
    cuda_source = (src / 'ipc_sum.cu').read_bytes()
    src_hash = {name: hashlib.sha256(raw).hexdigest() for name, raw in snapshots.items()}
    src_hash['ipc_sum.cu'] = hashlib.sha256(cuda_source).hexdigest()
    payload = [f'# Self-contained CS336 Assignment 3 submission for {group}.']
    inlining = {**settings, 'IPC_CUDA_SOURCE': cuda_source.decode('utf-8')}
    payload.extend(_inline_module(path, snapshots[name], inlining) for name, path in sources.items())
    code = '\n\n'.join(payload) + '\n'
    compile(code, str(out), 'exec')
    raw = code.encode('utf-8')
    expected = hashlib.sha256(raw).hexdigest()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _replace_pair(out, raw, {'group': group, 'file': out.name, 'sha256': expected,
                             'sources': src_hash, 'settings': settings})
    return out, expected
