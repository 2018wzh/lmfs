import contextlib
import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

IPC_CUDA_SOURCE = None
IPC_CHUNK_ELEMENTS = (32 << 20) // 4


def _ipc_source():
    if IPC_CUDA_SOURCE is not None:
        return IPC_CUDA_SOURCE
    return Path(__file__).with_name('ipc_sum.cu').read_text(encoding='utf-8')


def compile_ipc(cache, nvcc='/usr/local/cuda/bin/nvcc'):
    source = _ipc_source()
    root = Path(cache).expanduser() / hashlib.sha256(source.encode()).hexdigest()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = root / 'ipc_sum.so'
    if target.is_file():
        return target
    with tempfile.TemporaryDirectory(prefix='build-', dir=root) as temp:
        src, out = Path(temp) / 'ipc_sum.cu', Path(temp) / 'ipc_sum.so'
        src.write_text(source, encoding='utf-8')
        command = [nvcc, '-O3', '-std=c++17', '-gencode', 'arch=compute_80,code=sm_80', '-Xcompiler', '-fPIC',
                   '-shared', str(src), '-o', str(out)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            raise RuntimeError(f'nvcc IPC build failed: {result.stderr}')
        os.replace(out, target)
    return target


class IPCGenerations:
    def __init__(self, *, slots=2):
        self.slots = slots
        self.generation = 0

    def next(self, wait_for_read, acknowledge):
        generation = self.generation
        slot = generation % self.slots
        if generation >= self.slots:
            wait_for_read(slot)
            acknowledge(generation - self.slots)
        self.generation += 1
        return generation, slot

    def drain(self, wait_for_read, acknowledge):
        for slot in range(min(self.generation, self.slots)):
            wait_for_read(slot)
        acknowledge(self.generation)


def _ipc_library(path):
    lib = ctypes.CDLL(str(path))
    ptr, i = ctypes.c_void_p, ctypes.c_int
    types = {
        'capable': ([i, i, ptr, i], i), 'create': ([ctypes.POINTER(ptr), ptr], i),
        'open': ([ptr, ptr], i), 'publish': ([ptr, i, ptr, i, ptr], i),
        'read': ([ptr, i, i, ptr, i, ptr], i), 'wait': ([ptr, i], i),
        'close': ([ptr], i), 'free': ([ptr], None), 'error': ([i], ctypes.c_char_p),
    }
    for name, (args, returns) in types.items():
        fn = getattr(lib, 'a3_ipc_' + name)
        fn.argtypes, fn.restype = args, returns
    return lib


def _ipc_nvlink(bus0, bus1):
    query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,pci.bus_id', '--format=csv,noheader'], text=True, timeout=10)
    mapping = {bus.lower()[-12:]: 'GPU' + index for index, bus in
               ((s.strip() for s in row.split(',')) for row in query.splitlines())}
    a, b = mapping[bus0.lower()[-12:]], mapping[bus1.lower()[-12:]]
    topo = subprocess.check_output(['nvidia-smi', 'topo', '-m'], text=True, timeout=10)
    rows = [row.split() for row in topo.splitlines() if row.strip()]
    header = next(row for row in rows if a in row and b in row)
    values = {row[0]: row[1:] for row in rows if row[0] in (a, b)}
    return values[a][header.index(b)].startswith('NV') and values[b][header.index(a)].startswith('NV')


class _IPCRuntime:
    def __init__(self, rank, device, control, library):
        self.rank, self.device, self.control, self.lib = rank, device, control, library
        self.ctx = ctypes.c_void_p()
        self.sequence = IPCGenerations()

    def call(self, name, *args):
        code = getattr(self.lib, 'a3_ipc_' + name)(*args)
        if code:
            raise RuntimeError(f'CUDA IPC {name}: {self.lib.a3_ipc_error(code).decode()}')

    def exchange(self, value):
        both = [None, None]
        dist.all_gather_object(both, value, group=self.control)
        return both

    def consensus(self, stage, generation):
        value = (stage, generation)
        if any(v != value for v in self.exchange(value)):
            raise RuntimeError(f'IPC generation disagreement at {value}')

    def __call__(self, value):
        if not value.is_contiguous() or value.dtype != torch.float32 or value.device != self.device or value.numel() == 0:
            raise ValueError('Expected a nonempty contiguous FP32 buffer on local CUDA device')
        stream = torch.cuda.current_stream(self.device).cuda_stream
        flat = value.view(-1)
        for part in flat.split(IPC_CHUNK_ELEMENTS):
            generation, slot = self.sequence.next(lambda s: self.call('wait', self.ctx, s),
                                                   lambda g: self.consensus('consumed', g))
            self.call('publish', self.ctx, slot, part.data_ptr(), part.numel(), stream)
            self.consensus('ready', generation)
            self.call('read', self.ctx, slot, self.rank, part.data_ptr(), part.numel(), stream)
        return value

    def drain(self):
        self.sequence.drain(lambda s: self.call('wait', self.ctx, s), lambda g: self.consensus('drain', g))


@contextlib.contextmanager
def ipc_row_sum(rank, device, policy):
    if policy == 'nccl':
        yield None
        return
    if policy not in ('ipc', 'auto'):
        raise ValueError(f'Unknown TP row backend: {policy}')
    if device.type != 'cuda':
        if policy == 'ipc':
            raise RuntimeError('IPC SUM requires two assigned CUDA devices and NVLink')
        yield None
        return
    control = dist.new_group(backend='gloo')
    ipc = None
    opened = False
    try:
        local = None
        try:
            if platform.system() != 'Linux' or torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError('IPC SUM requires Linux/SM80')
            cache = os.environ.get('A3_IPC_CACHE', str(Path(tempfile.gettempdir()) / f'a3-ipc-{os.getuid()}'))
            path = compile_ipc(cache)
            ipc = _IPCRuntime(rank, device, control, _ipc_library(path))
            bus = ctypes.create_string_buffer(32)
            ipc.call('capable', device.index, 1 - device.index, bus, len(bus))
            local = {'host': platform.node(), 'bus': bus.value.decode()}
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            local = {'error': str(exc)}
        values = [None, None]
        dist.all_gather_object(values, local, group=control)
        if any('error' in v for v in values):
            if policy == 'ipc':
                raise RuntimeError(f'IPC unavailable: {values}')
            yield None
            return
        error = None
        try:
            if values[0]['host'] != values[1]['host'] or not _ipc_nvlink(values[0]['bus'], values[1]['bus']):
                raise RuntimeError('IPC peers are not on the same host with bidirectional NVLink')
        except (KeyError, StopIteration, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            error = str(exc)
        errors = ipc.exchange(error)
        if any(v is not None for v in errors):
            if policy == 'ipc':
                raise RuntimeError(f'IPC topology check failed: {errors}')
            yield None
            return
        handles = ctypes.create_string_buffer(256)
        try:
            ipc.call('create', ctypes.byref(ipc.ctx), handles)
            creation = handles.raw
        except RuntimeError as exc:
            creation = str(exc)
        exported = ipc.exchange(creation)
        if any(isinstance(v, str) for v in exported):
            if policy == 'ipc':
                raise RuntimeError(f'IPC allocation failed: {exported}')
            yield None
            return
        error = None
        try:
            ipc.call('open', ipc.ctx, ctypes.create_string_buffer(exported[1-rank], 256))
        except RuntimeError as exc:
            error = str(exc)
        opened = True
        errors = ipc.exchange(error)
        if any(v is not None for v in errors):
            if policy == 'ipc':
                raise RuntimeError(f'IPC handle import failed: {errors}')
            yield None
            return
        yield ipc
        ipc.drain()
    finally:
        if opened:
            ipc.call('close', ipc.ctx)
            dist.barrier(group=control)
        if ipc is not None and ipc.ctx:
            ipc.call('free', ipc.ctx)
        dist.destroy_process_group(control)
