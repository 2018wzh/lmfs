import inspect
import os
import tempfile
from pathlib import Path

from .assets import atomic_json, environment, sha256


def _compile_specs(providers):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget('cuda', 80, 32)
    named_arguments = 'constexprs' in inspect.signature(ASTSource).parameters
    report = []
    for provide in providers:
        for fn, signature, constants, options in provide():
            if named_arguments:
                name = lambda key: fn.arg_names[key] if isinstance(key, int) else key
                constexprs = {name(k): v for k, v in constants.items()}
                args = {name(k): v for k, v in signature.items()}
                args.update(dict.fromkeys(constexprs, 'constexpr'))
                src = ASTSource(fn, args, constexprs)
            else:
                # Triton 3.1's ASTSource uses positions for runtime arguments.
                args = {fn.arg_names.index(k) if isinstance(k, str) else k: v for k, v in signature.items()}
                src = ASTSource(fn, args, constants)
            kernel = triton.compile(src, target=target, options=options)
            cubin = kernel.asm['cubin']
            if not cubin.startswith(b'\x7fELF'):
                raise RuntimeError(f'{fn.__name__}: no SM80 cubin')
            report.append({'name': fn.__name__, 'signature': signature, 'constants': constants,
                           'options': options, 'cubin_bytes': len(cubin), 'status': 'compiled'})
    return report


def offline_parallel_compile():
    from .parallel.attention_kernels import attention_sm80_specs
    from .parallel.gemm_kernels import gemm_sm80_specs
    from .parallel.int8_gemm import int8_sm80_specs

    return _compile_specs((gemm_sm80_specs, int8_sm80_specs, attention_sm80_specs))


def offline_training_compile():
    from .research.recurrent import recurrent_sm80_specs
    from .train.ops import training_sm80_specs
    from .train.optim import optimizer_sm80_specs

    return _compile_specs((training_sm80_specs, optimizer_sm80_specs, recurrent_sm80_specs))


def cpu_preflight(*, data, run, compile_sm80=False):
    import torch

    from .owt import Corpus, SEQ, verify_manifest

    if torch.cuda.is_initialized():
        raise RuntimeError('CPU preflight must run without a CUDA context')
    root = Path(data) / 'owt'
    manifest = verify_manifest(root)
    train, valid = (Corpus(root, name, manifest) for name in ('train', 'valid'))
    train.batch([0], SEQ)
    valid.batch(valid.offsets[:1], SEQ, docs=True)
    run = Path(run)
    run.mkdir(parents=True, exist_ok=False)
    report = {'environment': environment(), 'data_sha256': sha256(root / 'manifest.json'),
              'tokens': manifest['count'], 'validation_targets': SEQ * len(valid.offsets),
              'cuda_runtime': 'runtime_pending', 'sm80': 'not_requested'}
    if compile_sm80:
        from .parallel.ipc import _ipc_library, compile_ipc

        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise RuntimeError("Offline compilation requires CUDA_VISIBLE_DEVICES='' explicitly")
        with tempfile.TemporaryDirectory(prefix='a3-sm80-', dir=run) as cache:
            old_cache = os.environ.get('TRITON_CACHE_DIR')
            os.environ['TRITON_CACHE_DIR'] = cache
            try:
                report['sm80'] = offline_parallel_compile() + offline_training_compile()
                ipc = compile_ipc(Path(cache) / 'ipc')
                _ipc_library(ipc.absolute())
                report['ipc'] = {'status': 'compiled', 'sha256': sha256(ipc), 'bytes': ipc.stat().st_size}
            finally:
                if old_cache is None:
                    os.environ.pop('TRITON_CACHE_DIR', None)
                else:
                    os.environ['TRITON_CACHE_DIR'] = old_cache
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU preflight initialized CUDA')
    path = run / 'preflight.json'
    atomic_json(path, report)
    return path
