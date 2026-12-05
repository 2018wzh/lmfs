import contextlib
import itertools
import math
import multiprocessing
import os
import tempfile
import zipfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from .ipc import ipc_row_sum
from .kernels import (CPUProjectionOps, CUDAOps, FROZEN_OVERLAP, FROZEN_POLICY, FROZEN_PP_DW_GROUP,
                      FROZEN_PP_DW_ORDERED, FROZEN_PP_POLICY, FROZEN_PP_SCHEDULE, FROZEN_ROW_BACKEND,
                      FROZEN_ROW_CHUNKS, FROZEN_ROW_OVERLAP, FROZEN_TP_PACK_QKV, FROZEN_TP_SUM_FFN_BACKWARD)
from .pp import PP_NAMES, pp_forward_backward
from .tp import TP_NAMES, _tp_head_dim, tp_forward_backward, tp_shard_dims

_GROUP_CALLS = itertools.count()


def parallel_backend():
    name = os.environ.get('A3_PARALLEL_BACKEND', 'nccl')
    if name not in ('nccl', 'gloo'):
        raise ValueError(f'Unsupported backend: {name}')
    return name


def _spawn_parallel_rank(rank, worker, args, rendezvous):
    os.environ['_A3_PARALLEL_DIR'] = rendezvous
    worker(rank, *args)


def spawn_parallel(worker, args=()):
    """Run a local pair with an isolated rendezvous shared by both children."""
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory(prefix='a3-rendezvous-') as rendezvous:
        mp.spawn(_spawn_parallel_rank, args=(worker, args, rendezvous), nprocs=2)


@contextlib.contextmanager
def parallel_group(rank, world_size, backend):
    if world_size != 2 or rank not in (0, 1):
        raise ValueError('This implementation requires rank 0/1 and world_size=2')
    device = torch.device('cpu')
    if backend == 'nccl':
        local = int(os.environ.get('LOCAL_RANK', rank))
        if torch.cuda.device_count() != world_size or local not in (0, 1):
            raise RuntimeError('NCCL requires exactly two allocated visible CUDA devices')
        device = torch.device('cuda', local)
        torch.cuda.set_device(device)
    if dist.is_initialized():
        if (dist.get_rank(), dist.get_world_size(), dist.get_backend()) != (rank, world_size, backend):
            raise ValueError('Existing process group does not match rank, size and backend')
        yield device
        return
    timeout = timedelta(seconds=int(os.environ.get('A3_COLLECTIVE_TIMEOUT', '600')))
    path = None
    rendezvous = os.environ.get('_A3_PARALLEL_DIR')
    standalone = False
    if rendezvous is not None:
        path = Path(rendezvous) / str(next(_GROUP_CALLS))
    elif 'MASTER_ADDR' in os.environ and 'MASTER_PORT' in os.environ:
        dist.init_process_group(backend, rank=rank, world_size=world_size, timeout=timeout)
    else:
        parent = multiprocessing.parent_process()
        if parent is None:
            raise RuntimeError('No rendezvous: launch with torchrun or spawn both ranks from one process')
        # Standalone ABI callers can spawn one pair per parent, in either rank order.
        # Our launchers give each pair an explicit, isolated directory instead.
        private = Path(tempfile.gettempdir()) / f'a3-{parent.pid}-{next(_GROUP_CALLS)}'
        private.mkdir(mode=0o700, exist_ok=True)
        path = private / 'store'
        standalone = True
    if path is not None:
        dist.init_process_group(backend, store=dist.FileStore(str(path), world_size),
                                rank=rank, world_size=world_size, timeout=timeout)
    try:
        yield device
    finally:
        dist.destroy_process_group()
        # FileStore removes its own file when the last rank releases it.
        if standalone and not path.exists():
            with contextlib.suppress(FileNotFoundError):
                path.parent.rmdir()


def _spec(task, data, config, n_heads, microbatches, *, cuda_attention):
    if (data is None) == (config is None):
        raise ValueError('Exactly one of input and config must be provided')
    if task == 'tp':
        if data is None:
            b, t, d, f, h = (config[key] for key in ('B', 'T', 'd_model', 'd_ff', 'n_heads'))
        else:
            b, t, d = data['x'].shape
            f = data['ffn.fc1.weight'].shape[0]
            h = n_heads
        if any(type(n) is not int or n <= 0 for n in (b, t, d, f, h)) or h % 2 or f % 2:
            raise ValueError('Invalid TP dimensions or indivisible sharding')
        _tp_head_dim(d, h, cuda_attention=cuda_attention)
        xshape = (b, t, d)
        shapes = dict(zip(TP_NAMES, [(d,)] * 4 + [(d, d)] * 4 + [(f, d), (d, f)], strict=True))
    else:
        if data is None:
            b, d = config['B'], config['D']
        else:
            b, d = data['x'].shape
        if any(type(n) is not int or n <= 0 for n in (b, d, microbatches)):
            raise ValueError('Invalid PP batch, width, or microbatch count')
        xshape = (b, d)
        shapes = dict.fromkeys(PP_NAMES, (d, d))
        h = None
    if data is not None:
        for name, shape in (('x', xshape), *shapes.items()):
            array = data[name]
            if not isinstance(array, torch.Tensor) or array.dtype != torch.float32 or tuple(array.shape) != shape:
                raise ValueError(f'{name}: expected FP32 tensor {shape}')
    return xshape, shapes, h


def _init_weight(shape, full_shape, generator, device):
    scale = math.sqrt(full_shape[0])
    return torch.randn(shape, device=device, dtype=torch.float32, generator=generator).div_(scale)


def _result_arrays(task, rank, out, grads, xshape, shapes, device):
    """Transfer one tensor at a time, leaving shard concatenation to the writer."""
    if rank == 0:
        if task == 'pp':
            out = torch.empty(xshape, device=device, dtype=torch.float32)
            dist.recv(out, 1)
        yield 'out', out, None, None
        del out
    elif task == 'pp':
        dist.send(out.contiguous(), 0)
    axis_by_name = tp_shard_dims() if task == 'tp' else {}
    for name, shape in shapes.items():
        remote = None
        axis = axis_by_name.get(name)
        if axis is not None:
            if rank == 1:
                dist.send(grads.pop(name).contiguous(), 0)
                continue
            value = grads.pop(name)
            remote = torch.empty_like(value, memory_format=torch.contiguous_format)
            dist.recv(remote, 1)
        elif task == 'pp' and name in PP_NAMES[4:]:
            if rank == 1:
                dist.send(grads.pop(name).contiguous(), 0)
                continue
            value = torch.empty(shape, device=device, dtype=torch.float32)
            dist.recv(value, 1)
        elif rank == 0:
            value = grads.pop(name)
        else:
            continue
        yield name + '_grad', value, remote, axis


def _check_result_io(failure, device):
    dist.broadcast_object_list(failure, src=0, device=device)
    if failure[0] is not None:
        raise failure[0]


@contextlib.contextmanager
def _result_archive(collect, rank, path, device):
    if not collect:
        yield None
        return

    failure = [None]
    with contextlib.ExitStack() as cleanup, contextlib.ExitStack() as files:
        if rank == 0:
            import numpy as np

            try:
                if not path:
                    raise ValueError('TPPP_RESULT_PATH must be set on rank 0 for input mode')
                path = Path(path)
                if path.is_dir():
                    raise IsADirectoryError(f'TPPP_RESULT_PATH is a directory: {path}')
                path.parent.mkdir(parents=True, exist_ok=True)
                fp = tempfile.NamedTemporaryFile('w+b', dir=path.parent, prefix=f'.{path.name}.',
                                                 suffix='.part', delete=False)
                part = Path(fp.name)
                cleanup.callback(part.unlink, missing_ok=True)
                files.enter_context(fp)
                archive = files.enter_context(zipfile.ZipFile(fp, 'w', allowZip64=True))
            except (OSError, ValueError) as exc:
                failure[0] = exc
        _check_result_io(failure, device)

        def write(name, tensor, remote, axis):
            if failure[0] is not None:
                return  # Still consume every transfer in the result protocol.
            if remote is not None:
                tensor = torch.cat((tensor, remote), dim=axis)
            value = tensor.detach().to(device='cpu', dtype=torch.float32).numpy()
            try:
                with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                    np.lib.format.write_array(stream, value, allow_pickle=False)
            except OSError as exc:
                failure[0] = exc

        yield write if rank == 0 else None
        if rank == 0:
            try:
                files.close()
                if failure[0] is None:
                    os.replace(part, path)
            except OSError as exc:
                if failure[0] is None:
                    failure[0] = exc
            try:
                cleanup.close()
            except OSError as exc:
                if failure[0] is None:
                    failure[0] = exc
        _check_result_io(failure, device)


@torch.no_grad()
def run_parallel(task, rank, world_size, data, config, *, microbatches=4, n_heads=16, result_path=None,
                 backend=None, ops=None, row_chunks=FROZEN_ROW_CHUNKS, overlap=FROZEN_OVERLAP,
                 schedule=FROZEN_PP_SCHEDULE, row_sum=None, row_overlap=FROZEN_ROW_OVERLAP,
                 diagnostics=False):
    if world_size != 2 or rank not in (0, 1):
        raise ValueError('This implementation requires rank 0/1 and world_size=2')
    backend = backend or parallel_backend()
    cuda_attention = backend == 'nccl' and (ops is None or isinstance(ops, CUDAOps))
    xshape, shapes, heads = _spec(task, data, config, n_heads, microbatches, cuda_attention=cuda_attention)
    collect = data is not None
    check_finite = os.environ.get('A3_CHECK_FINITE') == '1'
    with (parallel_group(rank, world_size, backend) as device,
          _result_archive(collect, rank, result_path, device) as write_result):
        generator = torch.Generator(device=device).manual_seed(2026 * rank)
        selected_ops = ops
        if selected_ops is None:
            policy = FROZEN_POLICY if task == 'tp' else FROZEN_PP_POLICY
            selected_ops = CPUProjectionOps(policy) if backend == 'gloo' else CUDAOps(policy)
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32 if backend == 'nccl' else None
        if previous_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            if task == 'tp':
                axes = tp_shard_dims()
                shards = {}
                for name, shape in shapes.items():
                    axis = axes.get(name)
                    if data is None:
                        local_shape = list(shape)
                        if axis is not None:
                            local_shape[axis] //= 2
                        shards[name] = _init_weight(local_shape, shape, generator, device)
                        if axis is None:
                            dist.broadcast(shards[name], 0)
                    else:
                        tensor = data[name]
                        if axis is not None:
                            size = shape[axis] // 2
                            tensor = tensor.narrow(axis, size * rank, size)
                        shards[name] = tensor.to(device=device, memory_format=torch.contiguous_format)
                if data is None:
                    x = (torch.randn(xshape, device=device, dtype=torch.float32, generator=generator)
                         if rank == 0 else torch.empty(xshape, device=device, dtype=torch.float32))
                    dist.broadcast(x, 0)
                else:
                    x = data['x'].to(device=device)
                with ipc_row_sum(rank, device, FROZEN_ROW_BACKEND) as peer_sum:
                    out, dx, grads = tp_forward_backward(x, shards, heads, selected_ops, row_chunks=row_chunks,
                                                         overlap=overlap, row_sum=row_sum or peer_sum,
                                                         row_overlap=row_overlap, pack_qkv=FROZEN_TP_PACK_QKV,
                                                         sum_ffn_backward=FROZEN_TP_SUM_FFN_BACKWARD)
            else:
                names = PP_NAMES[rank * 4:(rank + 1) * 4]
                local = tuple((_init_weight(shapes[name], shapes[name], generator, device) if data is None
                               else data[name].to(device=device, memory_format=torch.contiguous_format))
                              for name in names)
                out, dx, grads = pp_forward_backward(rank, *xshape, local, microbatches, selected_ops, device=device,
                                                     x=data['x'] if data is not None and rank == 0 else None,
                                                     collect=collect, schedule=schedule, seed=0,
                                                     check_finite=check_finite, dw_group=FROZEN_PP_DW_GROUP,
                                                     dw_ordered=FROZEN_PP_DW_ORDERED)
            if check_finite:
                flags = [torch.isfinite(g).all() for g in grads.values()]
                if task == 'tp':
                    flags.extend(torch.isfinite(t).all() for t in (out, dx))
                finite = torch.stack(flags).all().to(torch.int32)
                dist.all_reduce(finite, dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError('Nonfinite output or gradient')
            if collect:
                for entry in _result_arrays(task, rank, out, grads, xshape, shapes, device):
                    write_result(*entry)
                    del entry
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            if not collect:
                dist.barrier()
            return (out, dx) if diagnostics else None
        finally:
            if previous_tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = previous_tf32


def tensor_parallelism_main(rank: int, world_size: int, input: dict, config: dict):
    run_parallel('tp', rank, world_size, input, config, result_path=os.environ.get('TPPP_RESULT_PATH'))


def pipeline_parallelism_main(rank: int, world_size: int, input: dict, config: dict, num_micro_batches: int = 4):
    run_parallel('pp', rank, world_size, input, config, microbatches=num_micro_batches,
                 result_path=os.environ.get('TPPP_RESULT_PATH'))
