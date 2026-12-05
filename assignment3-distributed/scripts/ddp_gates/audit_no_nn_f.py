import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

SOURCES = frozenset({'ops.py', 'attention.py', 'model.py', 'optimizer.py', 'data.py', 'train.py'})
LOCAL_MODULES = frozenset(Path(name).stem for name in SOURCES)
DEPENDENCIES = frozenset({'torch', 'numpy', 'triton', 'swanlab', 'dotenv', 'tiktoken'})
FORBIDDEN = frozenset({
    'torch.nn', 'torch.optim', 'torch._C', 'torch._VF', 'torch._ops', 'torch.ops', 'torch.library', 'torch.aten',
    'torch._dynamo', 'torch._inductor', 'torch.compile', 'torch.func', 'torch.hub', 'torch.jit',
    'torch.distributed.optim', 'torch.distributed.nn', 'torch.distributed._functional_collectives',
    'torch.autograd.functional', 'torch.fx', 'numpy.ctypeslib', 'numpy.f2py',
    'builtins', 'ctypes', 'inspect', 'importlib', 'imp', 'marshal', 'pickle', 'runpy', 'pkgutil', 'zipimport',
    'torch.load', 'torch.serialization', 'torch.cuda.amp', 'torch.amp', 'torch.utils.cpp_extension',
    'sys._getframe', 'sys.meta_path', 'sys.path_hooks', 'sys.path_importer_cache',
    'os.system', 'os.popen', 'os.posix_spawn', 'os.posix_spawnp', 'os.fork', 'os.forkpty',
    'pydoc', 'pickletools', 'code', 'codeop', 'shelve', 'multiprocessing', 'torch.multiprocessing',
})
# Tensor-level arithmetic and reductions remain permitted; fused layers and dispatch do not.
FUSED_OPS = frozenset({
    'batch_norm', 'binary_cross_entropy', 'conv1d', 'conv2d', 'conv3d', 'cross_entropy',
    'dropout', 'embedding', 'embedding_bag', 'gelu', 'group_norm', 'instance_norm',
    'layer_norm', 'linear', 'native_batch_norm', 'native_group_norm', 'native_layer_norm',
    'log_softmax', 'softmax', 'relu', 'nll_loss', 'rms_norm', 'scaled_dot_product_attention',
    'silu', 'softplus', 'multi_head_attention_forward',
})
REFLECTION = frozenset({
    '__import__', '__builtins__', 'getattr', 'setattr', 'delattr', 'hasattr', 'globals', 'locals',
    'vars', 'eval', 'exec', 'compile', 'breakpoint', '__getattr__', '__getattribute__',
    '__setattr__', '__delattr__', '__dict__', '__globals__', '__loader__', '__class__', '__class_getitem__',
    '__subclasses__', '__mro__', '__bases__', '__code__', '__closure__', '__self__', '__wrapped__', '__reduce__',
    'f_globals', 'f_locals', 'f_builtins', 'gi_frame', 'cr_frame', 'ag_frame', 'tb_frame',
    'attrgetter', 'methodcaller', 'modules', '__spec__', '__reduce_ex__',
})


def _forbidden(path):
    if any(path == prefix or path.startswith(prefix + '.') for prefix in FORBIDDEN):
        return True
    parts = path.split('.')
    if parts[0] == 'os' and len(parts) > 1 and parts[1].startswith(('exec', 'spawn')):
        return True
    if parts[0] == 'torch':
        return any(part.strip('_') in FUSED_OPS or part.startswith('_') and part not in {'_assert', '_assert_async'}
                   for part in parts[1:])
    return False


def audit_source(source, filename):
    findings = set()

    def flag(node, reason):
        findings.add((node.lineno, node.col_offset + 1, reason))

    try:
        tree = ast.parse(source, filename=filename)
    except (SyntaxError, ValueError, RecursionError) as exc:
        line = (exc.lineno or 1) if isinstance(exc, SyntaxError) else 1
        column = (exc.offset or 1) if isinstance(exc, SyntaxError) else 1
        return [{'file': filename, 'line': line, 'column': column, 'reason': str(exc)}]
    nodes = list(ast.walk(tree))
    aliases = {}

    def bind(name, paths):
        known = aliases.setdefault(name, set())
        added = paths - known
        known.update(added)
        return bool(added)

    def check_import(node, path):
        root = path.split('.', 1)[0]
        if (_forbidden(path) or root not in DEPENDENCIES | LOCAL_MODULES | sys.stdlib_module_names
                or path.rsplit('.', 1)[-1] in REFLECTION or (root == 'subprocess' and '.' in path)):
            flag(node, f'forbidden import: {path}')

    for node in nodes:
        if isinstance(node, ast.Import):
            for entry in node.names:
                check_import(node, entry.name)
                root = entry.name.split('.')[0]
                bind(entry.asname or root, {entry.name if entry.asname else root})
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module is None:
                flag(node, 'relative import in flat submission')
                continue
            for entry in node.names:
                if entry.name == '*':
                    flag(node, f'wildcard import: {node.module}')
                path = f'{node.module}.{entry.name}'
                check_import(node, path)
                bind(entry.asname or entry.name, {path})

    def paths(expr):
        if isinstance(expr, ast.Name):
            return aliases.get(expr.id, {expr.id} if expr.id in REFLECTION | DEPENDENCIES | LOCAL_MODULES else set())
        if isinstance(expr, ast.Attribute):
            return {f'{p}.{expr.attr}' for p in paths(expr.value)}
        if isinstance(expr, ast.IfExp):
            return paths(expr.body) | paths(expr.orelse)
        if isinstance(expr, ast.BoolOp):
            return set().union(*(paths(value) for value in expr.values))
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            return set().union(*(paths(item) for item in expr.elts))
        if isinstance(expr, ast.Dict):
            return set().union(*(paths(item) for item in expr.values))
        if isinstance(expr, ast.Subscript):
            return paths(expr.value)
        return set()

    def assign(target, value):
        if isinstance(target, ast.Name):
            return bind(target.id, paths(value))
        if isinstance(target, (ast.List, ast.Tuple)) and isinstance(value, (ast.List, ast.Tuple)):
            return any([assign(left, right) for left, right in zip(target.elts, value.elts)])
        return False

    # Resolve name copies independent of source order. Alias sets union across scopes;
    # rebinding a name does not erase a forbidden resolution in another branch or scope.
    assignments = [(target, node.value) for node in nodes if isinstance(node, ast.Assign) for target in node.targets]
    assignments.extend((node.target, node.value) for node in nodes
                       if isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None)
    # Bound the propagation depth: self-referential attribute assignments cannot grow without limit.
    for _ in assignments:
        if not any([assign(target, value) for target, value in assignments]):
            break

    allowed_device_probe = set()
    for node in nodes:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if paths(node.func) == {'subprocess.check_output'} and len(node.args) == 1:
                command = node.args[0]
                if (isinstance(command, (ast.List, ast.Tuple))
                        and [item.value for item in command.elts if isinstance(item, ast.Constant)]
                        == ['nvidia-smi', '-i', '2,3', '--query-gpu=uuid,pci.bus_id', '--format=csv,noheader']
                        and len(command.elts) == 5 and len(node.keywords) == 1
                        and node.keywords[0].arg == 'text' and isinstance(node.keywords[0].value, ast.Constant)
                        and node.keywords[0].value.value is True):
                    allowed_device_probe.add(node.func)

    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in REFLECTION:
            flag(node, f'dynamic access: {node.id}')
            continue
        if isinstance(node, ast.Attribute) and node.attr in REFLECTION:
            flag(node, f'dynamic access: {node.attr}')
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr.strip('_') in FUSED_OPS:
            base = paths(node.func.value)
            if not base or base - LOCAL_MODULES:
                flag(node, f'forbidden operation: {node.func.attr}')
        if isinstance(node, ast.Subscript) and paths(node.value).intersection({'torch', 'subprocess'}):
            # Module tables are not needed for static imports; container copies can obscure their dispatch.
            flag(node, 'dynamic module access')
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            for path in paths(node):
                if _forbidden(path) or (path.startswith('subprocess.') and node not in allowed_device_probe):
                    flag(node, f'forbidden access: {path}')
                if not isinstance(node, ast.Attribute) and path.rsplit('.', 1)[-1] in REFLECTION:
                    flag(node, f'dynamic access: {path}')
    return [{'file': filename, 'line': line, 'column': column, 'reason': reason}
            for line, column, reason in sorted(findings)]


def audit(directory):
    directory = Path(directory)
    files, findings = {}, []
    if not directory.is_dir():
        findings.append({'file': str(directory), 'line': 1, 'column': 1, 'reason': 'not a directory'})
    else:
        for path in sorted(directory.rglob('*.py')):
            name = path.relative_to(directory).as_posix()
            try:
                if path.is_symlink() or path.resolve() != directory.resolve() / name:
                    raise ValueError('source must be local, not symlinked')
                source = path.read_bytes()
                files[name] = hashlib.sha256(source).hexdigest()
                findings.extend(audit_source(source, name))
            except (OSError, ValueError, RecursionError) as exc:
                findings.append({'file': name, 'line': 1, 'column': 1, 'reason': str(exc)})
        if not files and not findings:
            findings.append({'file': str(directory), 'line': 1, 'column': 1, 'reason': 'no Python sources'})
    return {'passed': not findings, 'files': files, 'findings': findings}


def main():
    parser = argparse.ArgumentParser(description='Check submission source for forbidden operations.')
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = audit(args.directory)
    text = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output is None:
        sys.stdout.write(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
