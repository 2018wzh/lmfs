from contextlib import contextmanager
import ctypes
from pathlib import Path
import threading

import torch

_LIB_PATH = Path(__file__).resolve().with_name("managed_allocator.so")
_LOCK = threading.Lock()
_LIB = None
_POOLS = {}

_CPU = -1
_PREFERRED_LOCATION = 3
_ACCESSED_BY = 5


def _get_pool(device: int):
    global _LIB
    with _LOCK:
        if _LIB is None:
            if not _LIB_PATH.is_file():
                raise RuntimeError(f"Missing {_LIB_PATH.name}; run `make` first.")
            lib = ctypes.CDLL(str(_LIB_PATH))
            lib.managed_prefetch.argtypes = (
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p,
            )
            lib.managed_prefetch.restype = ctypes.c_int
            lib.managed_advise.argtypes = (
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
            )
            lib.managed_advise.restype = ctypes.c_int
            _LIB = lib
        if device not in _POOLS:
            with torch.cuda.device(device):
                alloc = torch.cuda.memory.CUDAPluggableAllocator(
                    str(_LIB_PATH), "managed_malloc", "managed_free"
                )
                _POOLS[device] = (alloc, torch.cuda.MemPool(alloc.allocator()))
        return _POOLS[device][1]


@contextmanager
def managed_scope(device):
    dev = torch.device(device)
    idx = torch.cuda.current_device() if dev.index is None else dev.index
    pool = _get_pool(idx)
    with torch.cuda.device(idx), torch.cuda.use_mem_pool(pool, device=idx):
        yield


def prefetch(tensor, dst: int = _CPU):
    stream = torch.cuda.current_stream(tensor.device)
    _LIB.managed_prefetch(tensor.data_ptr(), tensor.nbytes, dst, stream.cuda_stream)
    tensor.record_stream(stream)


def prefer_cpu(*tensors):
    for t in tensors:
        _LIB.managed_advise(t.data_ptr(), t.nbytes, _PREFERRED_LOCATION, _CPU)
        _LIB.managed_advise(t.data_ptr(), t.nbytes, _ACCESSED_BY, t.device.index)
        prefetch(t, _CPU)


def prefer_gpu(*tensors):
    for t in tensors:
        dev = t.device.index
        _LIB.managed_advise(t.data_ptr(), t.nbytes, _PREFERRED_LOCATION, dev)
        prefetch(t, dev)
