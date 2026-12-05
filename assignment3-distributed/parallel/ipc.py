import contextlib
import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

IPC_CUDA_SOURCE = None
IPC_CHUNK_ELEMENTS = (32 << 20) // 4
_IPC_CONTROL_TIMEOUT = timedelta(seconds=30)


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
        return acknowledge(self.generation)


def _ipc_library(path):
    lib = ctypes.CDLL(str(path))
    ptr, i = ctypes.c_void_p, ctypes.c_int
    types = {
        'bus_id': ([i, ptr, i], i), 'capable': ([i, ctypes.c_char_p], i),
        'create': ([ctypes.POINTER(ptr), ptr], i),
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
        self.control_failed = self.peer_stopping = self.finished = False
        self.failure = None

    def call(self, name, *args):
        code = getattr(self.lib, 'a3_ipc_' + name)(*args)
        if code:
            raise RuntimeError(f'CUDA IPC {name}: {self.lib.a3_ipc_error(code).decode()}')

    def peer(self, message):
        both = [None, None]
        try:
            dist.all_gather_object(both, message, group=self.control)
        except BaseException:
            self.control_failed = True
            raise
        return both[1 - self.rank]

    def _agree(self, stage, *key):
        message = (stage, key, None)
        other = self.peer(message)
        if other[0] == 'stop':
            self.peer_stopping = True
            raise RuntimeError(f'CUDA IPC peer stopped during {stage}: {other[2] or "unexpected end"}')
        if other[0] == 'closed':
            self.control_failed = True
        if other != message:
            raise RuntimeError(f'CUDA IPC protocol disagreement: {message[:2]} vs {other[:2]}')

    def _wait(self, slot):
        self.call('wait', self.ctx, slot)

    def __call__(self, value):
        if self.finished:
            raise RuntimeError('CUDA IPC reduction is closed')
        if self.failure is not None:
            raise RuntimeError(f'CUDA IPC reduction already failed: {self.failure}')
        try:
            total = value.numel()
            if not value.is_contiguous() or value.dtype != torch.float32 or value.device != self.device or not total:
                raise ValueError('Expected a nonempty contiguous FP32 buffer on local CUDA device')
            stream = torch.cuda.current_stream(self.device).cuda_stream
            base, element_size = value.data_ptr(), value.element_size()
            for start in range(0, total, IPC_CHUNK_ELEMENTS):
                count = min(total - start, IPC_CHUNK_ELEMENTS)
                ptr = base + start * element_size
                generation, slot = self.sequence.next(self._wait, lambda g: self._agree('consumed', g))
                self.call('publish', self.ctx, slot, ptr, count, stream)
                self._agree('ready', generation, total, count)
                self.call('read', self.ctx, slot, self.rank, ptr, count, stream)
        except BaseException as exc:
            self.failure = f'{type(exc).__name__}: {exc}'
            raise
        return value

    def finish(self, body_error):
        self.finished = True
        failure = self.failure if body_error is None else f'{type(body_error).__name__}: {body_error}'
        local_errors = []

        def wait(slot):
            try:
                self._wait(slot)
            except RuntimeError as exc:
                local_errors.append(str(exc))

        def stop(generation):
            if self.control_failed or self.peer_stopping:
                return None
            stage, peer_generation, peer_error = self.peer(('stop', generation, failure))
            if stage not in ('stop', 'ready', 'consumed'):
                self.control_failed = True
                raise RuntimeError(f'CUDA IPC control phase disagreement: stop vs {stage}')
            # The peer may have met our stop in a ready/consumed exchange. Its
            # next exchange will be the close acknowledgement, not another stop.
            if peer_error is None and (stage, peer_generation) != ('stop', generation):
                return f'unexpected peer phase {stage} at {peer_generation} (local generation {generation})'
            return peer_error

        try:
            peer_error = self.sequence.drain(wait, stop)
        finally:
            if not local_errors:
                try:
                    self.call('close', self.ctx)
                except RuntimeError as exc:
                    local_errors.append(str(exc))

        if not self.control_failed:
            stage, _, other_errors = self.peer(('closed', None, tuple(local_errors)))
            if stage != 'closed' or local_errors or other_errors:
                raise RuntimeError(f'CUDA IPC teardown failed: local={local_errors}, peer={stage, other_errors}')
            self.free()
        # A failed control exchange cannot prove that the peer unmapped our
        # exports. Leave those allocations to process teardown.
        if body_error is None:
            error = failure if failure is not None else peer_error
            if error is not None:
                raise RuntimeError(f'CUDA IPC stopped: {error}')

    def free(self):
        self.call('free', self.ctx)
        self.ctx = ctypes.c_void_p()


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
    device = torch.device('cuda', torch.cuda.current_device()) if device.index is None else device
    try:
        if platform.system() != 'Linux' or torch.cuda.get_device_capability(device) != (8, 0):
            raise RuntimeError('IPC SUM requires Linux/SM80')
        cache = os.environ.get('A3_IPC_CACHE') or str(Path(tempfile.gettempdir()) / f'a3-ipc-{os.getuid()}')
        library = _ipc_library(compile_ipc(cache))
        error = None
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        library, error = None, str(exc)

    control = dist.new_group(backend='gloo', timeout=_IPC_CONTROL_TIMEOUT)
    ipc = _IPCRuntime(rank, device, control, library)
    importing = False
    try:
        bus = ctypes.create_string_buffer(32)
        if error is None:
            try:
                ipc.call('bus_id', device.index, bus, len(bus))
            except RuntimeError as exc:
                error = str(exc)
        local = (platform.node(), bus.value, error)
        peer_host, peer_bus, peer_error = ipc.peer(local)
        if error is not None or peer_error is not None:
            if policy == 'ipc':
                raise RuntimeError(f'IPC unavailable: {error, peer_error}')
            yield None
            return

        try:
            if local[0] != peer_host or bus.value == peer_bus or not _ipc_nvlink(bus.value.decode(), peer_bus.decode()):
                raise RuntimeError('IPC peers must be distinct devices on the same host with bidirectional NVLink')
            ipc.call('capable', device.index, peer_bus)
        except (KeyError, StopIteration, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            error = str(exc)
        peer_error = ipc.peer(error)
        if error is not None or peer_error is not None:
            if policy == 'ipc':
                raise RuntimeError(f'IPC topology check failed: {error, peer_error}')
            yield None
            return

        with torch.cuda.device(device):
            handles = ctypes.create_string_buffer(256)
            try:
                ipc.call('create', ctypes.byref(ipc.ctx), handles)
                creation = handles.raw
            except RuntimeError as exc:
                creation = str(exc)
            exported = ipc.peer(creation)
            if isinstance(creation, str) or isinstance(exported, str):
                if ipc.ctx:
                    ipc.free()
                if policy == 'ipc':
                    raise RuntimeError(f'IPC allocation failed: {creation if isinstance(creation, str) else exported}')
                yield None
                return

            importing = True
            body_error = None
            try:
                try:
                    ipc.call('open', ipc.ctx, ctypes.create_string_buffer(exported, 256))
                except RuntimeError as exc:
                    error = str(exc)
                peer_error = ipc.peer(error)
                if error is None and peer_error is None:
                    yield ipc
            except BaseException as exc:
                body_error = exc
                raise
            finally:
                ipc.finish(body_error)

        if error is not None or peer_error is not None:
            if policy == 'ipc':
                raise RuntimeError(f'IPC handle import failed: {error, peer_error}')
            yield None
    finally:
        try:
            if ipc.ctx and not importing:
                with torch.cuda.device(device):
                    ipc.free()
        finally:
            dist.destroy_process_group(control)
