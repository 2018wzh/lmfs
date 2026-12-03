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
from .kernels import (CPUProjectionOps, CUDAOps, FROZEN_OVERLAP, FROZEN_POLICY, FROZEN_PP_SCHEDULE,
                      FROZEN_ROW_BACKEND, FROZEN_ROW_CHUNKS)
from .math_ops import ReferenceOps
from .pp import PP_NAMES, pp_forward_backward
from .tp import TP_NAMES, tp_forward_backward, tp_shard_dims

_GROUP_CALLS = itertools.count()


def parallel_backend():
    name = os.environ.get('A3_PARALLEL_BACKEND', 'nccl')
    if name not in ('nccl', 'gloo'):
        raise ValueError(f'Unsupported backend: {name}')
    return name


@contextlib.contextmanager
def parallel_group(rank, world_size, backend):
    if world_size != 2 or rank not in (0, 1):
        raise ValueError('This implementation requires rank 0/1 and world_size=2')
    timeout = timedelta(seconds=int(os.environ.get('A3_COLLECTIVE_TIMEOUT', '600')))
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
    path = None
    if 'MASTER_ADDR' in os.environ and 'MASTER_PORT' in os.environ:
        dist.init_process_group(backend, rank=rank, world_size=world_size, timeout=timeout)
    else:
        ident = multiprocessing.current_process()._identity
        if not ident:
            raise RuntimeError('No rendezvous: launch with torchrun or spawn both ranks from one process')
        # Consecutive identities within each spawn cohort distinguish groups from
        # the same parent, even if both groups are making their first call.
        cohort = ident[-1] - rank
        call = next(_GROUP_CALLS)
        private = Path(tempfile.gettempdir()) / f'a3-{os.getppid()}-{cohort}-{call}'
        private.mkdir(mode=0o700, exist_ok=True)
        path = private / 'store'
        dist.init_process_group(backend, store=dist.FileStore(str(path), world_size),
                                rank=rank, world_size=world_size, timeout=timeout)
    try:
        yield device
    finally:
        dist.destroy_process_group()
        # FileStore removes its own file when the last rank releases it.
        if path is not None and not path.exists():
            with contextlib.suppress(FileNotFoundError):
                path.parent.rmdir()


def _spec(task, data, config, n_heads, microbatches):
    if (data is None) == (config is None):
        raise ValueError('Exactly one of input and config must be provided')
    if task == 'tp':
        if data is None:
            b, t, d, f, h = (config[key] for key in ('B', 'T', 'd_model', 'd_ff', 'n_heads'))
        else:
            b, t, d = data['x'].shape
            f = data['ffn.fc1.weight'].shape[0]
            h = n_heads
        if any(type(n) is not int or n <= 0 for n in (b, t, d, f, h)) or d % h or h % 2 or f % 2:
            raise ValueError('Invalid TP dimensions or indivisible sharding')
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
    """Send one tensor at a time; rank 0 yields named full FP32 results."""
    if rank == 0:
        if task == 'pp':
            out = torch.empty(xshape, device=device, dtype=torch.float32)
            dist.recv(out, 1)
        yield 'out', out
        del out
    elif task == 'pp':
        dist.send(out.contiguous(), 0)
    axis_by_name = tp_shard_dims() if task == 'tp' else {}
    for name, shape in shapes.items():
        if name in axis_by_name:
            if rank == 1:
                dist.send(grads.pop(name).contiguous(), 0)
                continue
            local = grads.pop(name)
            remote = torch.empty_like(local, memory_format=torch.contiguous_format)
            dist.recv(remote, 1)
            value = torch.cat((local, remote), dim=axis_by_name[name])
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
        yield name + '_grad', value


def save_results(path, arrays):
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.part')
    try:
        with os.fdopen(fd, 'w+b') as fp, zipfile.ZipFile(fp, 'w', allowZip64=True) as archive:
            for name, tensor in arrays:
                with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
                    np.lib.format.write_array(stream, tensor.detach().to(device='cpu', dtype=torch.float32).numpy(),
                                              allow_pickle=False)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


@torch.no_grad()
def run_parallel(task, rank, world_size, data, config, *, microbatches=4, n_heads=16, result_path=None,
                 backend=None, ops=None, row_chunks=FROZEN_ROW_CHUNKS, overlap=FROZEN_OVERLAP,
                 schedule=FROZEN_PP_SCHEDULE, row_sum=None,
                 diagnostics=False):
    if world_size != 2 or rank not in (0, 1):
        raise ValueError('This implementation requires rank 0/1 and world_size=2')
    xshape, shapes, heads = _spec(task, data, config, n_heads, microbatches)
    if data is not None and not result_path:
        raise ValueError('TPPP_RESULT_PATH must be set for input mode')
    backend = backend or parallel_backend()
    collect = data is not None
    check_finite = os.environ.get('A3_CHECK_FINITE') == '1'
    with parallel_group(rank, world_size, backend) as device:
        generator = torch.Generator(device=device).manual_seed(2026 * rank)
        selected_ops = ops
        if selected_ops is None:
            if backend == 'gloo':
                selected_ops = ReferenceOps() if FROZEN_POLICY == 'ieee' else CPUProjectionOps(FROZEN_POLICY)
            else:
                selected_ops = CUDAOps()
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
                                                         overlap=overlap, row_sum=row_sum or peer_sum)
            else:
                names = PP_NAMES[rank * 4:(rank + 1) * 4]
                local = tuple((_init_weight(shapes[name], shapes[name], generator, device) if data is None
                               else data[name].to(device=device, memory_format=torch.contiguous_format))
                              for name in names)
                out, dx, grads = pp_forward_backward(rank, *xshape, local, microbatches, selected_ops, device=device,
                                                     x=data['x'] if data is not None and rank == 0 else None,
                                                     collect=collect, schedule=schedule, seed=0,
                                                     check_finite=check_finite)
            if check_finite:
                flags = [torch.isfinite(g).all() for g in grads.values()]
                if task == 'tp':
                    flags.extend(torch.isfinite(t).all() for t in (out, dx))
                finite = torch.stack(flags).all().to(torch.int32)
                dist.all_reduce(finite, dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError('Nonfinite output or gradient')
            if collect:
                arrays = _result_arrays(task, rank, out, grads, xshape, shapes, device)
                if rank == 0:
                    save_results(result_path, arrays)
                else:
                    for _ in arrays:
                        pass
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            # Keep the rendezvous alive until rank 0 has published the results.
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
