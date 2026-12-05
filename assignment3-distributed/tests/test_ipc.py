import contextlib
import ctypes
import os
import queue
import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch

from a3.parallel import ipc as ipc_module
from a3.parallel.ipc import IPCGenerations, ipc_row_sum


def test_ipc_ring_waits_for_both_consumers_before_third_publish():
    stages = queue.Queue()
    rendezvous = threading.Barrier(2, timeout=5)
    release_slow_reader = threading.Event()

    def rank(i):
        ring = IPCGenerations()

        def wait(slot):
            if i == 1 and ring.generation == 2:
                stages.put(('slow-reader', i, slot))
                if not release_slow_reader.wait(timeout=5):
                    raise TimeoutError('test did not release slow reader')

        def ack(generation):
            stages.put(('ack', i, generation))
            rendezvous.wait()

        for _ in range(3):
            gen, slot = ring.next(wait, ack)
            stages.put(('publish', i, gen, slot))
            rendezvous.wait()
        ring.drain(wait, ack)
        stages.put(('closed', i))

    jobs = [threading.Thread(target=rank, args=(i,)) for i in range(2)]
    for t in jobs:
        t.start()
    seen = set()
    for _ in range(6):
        seen.add(stages.get(timeout=5))
    assert seen == {('publish', r, g, g) for r in range(2) for g in range(2)} | {('slow-reader', 1, 0), ('ack', 0, 0)}
    release_slow_reader.set()
    for t in jobs:
        t.join(timeout=6)
        assert not t.is_alive()
    observed = set()
    while not stages.empty():
        observed.add(stages.get_nowait())
    assert observed == {('ack', 1, 0), *(('publish', r, 2, 0) for r in range(2)),
                        *(('ack', r, 3) for r in range(2)), *(('closed', r) for r in range(2))}


@pytest.mark.parametrize('rank', (0, 1))
def test_explicit_ipc_does_not_fall_back_on_cpu(rank):
    with pytest.raises(RuntimeError, match='requires two assigned CUDA'):
        with ipc_row_sum(rank, torch.device('cpu'), 'ipc'):
            pytest.fail('explicit IPC cannot publish a CPU fallback')
    with ipc_row_sum(rank, torch.device('cpu'), 'auto') as fallback:
        assert fallback is None


class _HostBuffer:
    device = torch.device('cuda:0')
    dtype = torch.float32

    def __init__(self, values):
        self.array = (ctypes.c_float * len(values))(*values)

    def numel(self):
        return len(self.array)

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return ctypes.addressof(self.array)

    @staticmethod
    def element_size():
        return ctypes.sizeof(ctypes.c_float)


class _HostIPC:
    buses = (b'0000:17:00.0', b'0000:91:00.0')

    def __init__(self, monkeypatch):
        self.active = threading.local()
        self.barrier = threading.Barrier(2, timeout=3)
        self.messages = [None, None]
        self.events = []
        self.exports = [{}, {}]
        self.pending = [{}, {}]
        self.generations = [[0, 0], [0, 0]]
        self.mapped = [False, False]
        self.fail = None
        monkeypatch.setenv('A3_IPC_CACHE', 'unused')
        monkeypatch.setattr(ipc_module, 'IPC_CHUNK_ELEMENTS', 16)
        monkeypatch.setattr(ipc_module, 'compile_ipc', lambda _: 'unused')
        monkeypatch.setattr(ipc_module, '_ipc_library', lambda _: self)
        monkeypatch.setattr(ipc_module.platform, 'system', lambda: 'Linux')
        monkeypatch.setattr(ipc_module, '_ipc_nvlink', lambda a, b: {a, b} == {x.decode() for x in self.buses})
        monkeypatch.setattr(torch.cuda, 'device', lambda _: contextlib.nullcontext())
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _: (8, 0))
        monkeypatch.setattr(torch.cuda, 'current_stream', lambda _: SimpleNamespace(cuda_stream=0))
        monkeypatch.setattr(ipc_module.dist, 'new_group', self.new_group)
        monkeypatch.setattr(ipc_module.dist, 'all_gather_object', self.gather)
        monkeypatch.setattr(ipc_module.dist, 'destroy_process_group', self.destroy_group)

    @property
    def rank(self):
        return self.active.rank

    def new_group(self, *, backend, timeout):
        assert backend == 'gloo' and timedelta() < timeout < timedelta(minutes=2)
        return self

    def gather(self, both, value, *, group):
        assert group is self
        self.events.append(('exchange', self.rank, value))
        self.messages[self.rank] = value
        self.barrier.wait()
        both[:] = self.messages
        self.barrier.wait()
        if self.fail == 'control' and isinstance(value, tuple) and value[0] == 'ready':
            raise RuntimeError('control connection lost')

    def destroy_group(self, control):
        assert control is self
        self.events.append(('destroy', self.rank))

    @staticmethod
    def a3_ipc_error(code):
        return b'injected CUDA failure'

    def a3_ipc_bus_id(self, device, bus, length):
        assert device == 0 and length > len(self.buses[self.rank])
        bus.value = self.buses[self.rank]
        return 0

    def a3_ipc_capable(self, local, peer_bus):
        # Both processes use cuda:0 with opposite visibility ordering.
        assert local == 0 and peer_bus == self.buses[1 - self.rank]
        return 0

    def a3_ipc_create(self, result, handles):
        ctypes.cast(result, ctypes.POINTER(ctypes.c_void_p))[0] = self.rank + 1
        handles[0] = bytes([self.rank + 1])
        return 0

    def a3_ipc_open(self, ctx, handles):
        assert ctx.value == self.rank + 1 and handles[0] == bytes([2 - self.rank])
        self.mapped[self.rank] = True
        return int(self.fail == 'open' and self.rank == 0)

    def a3_ipc_publish(self, ctx, slot, ptr, n, stream):
        rank = self.rank
        generation = self.generations[rank][slot]
        assert all(pending.get(slot, generation) >= generation for pending in self.pending)
        self.generations[rank][slot] += 1
        self.exports[rank][slot] = tuple((ctypes.c_float * n).from_address(ptr))
        self.pending[rank][slot] = generation
        self.events.append(('publish', rank, slot, n))
        return int(self.fail == 'publish' and rank == 0)

    def a3_ipc_read(self, ctx, slot, rank, ptr, n, stream):
        assert rank == self.rank and all(self.mapped)
        out = (ctypes.c_float * n).from_address(ptr)
        for i, (a, b) in enumerate(zip(self.exports[0][slot], self.exports[1][slot], strict=True)):
            out[i] = a + b
        self.events.append(('read', rank, slot, n))
        return int(self.fail == 'read' and rank == 0)

    def a3_ipc_wait(self, ctx, slot):
        self.events.append(('wait', self.rank, slot))
        if self.fail == 'wait' and self.rank == 0:
            return 1
        self.pending[self.rank].pop(slot, None)
        return 0

    def a3_ipc_close(self, ctx):
        assert not self.pending[self.rank], 'cannot unmap while the local stream still uses the peer'
        self.events.append(('close', self.rank))
        if self.fail == 'close' and self.rank == 0:
            return 1
        self.mapped[self.rank] = False
        return 0

    def a3_ipc_free(self, ctx):
        assert not any(self.mapped), 'cannot free while a peer mapping may still exist'
        self.events.append(('free', self.rank))

    def run(self, body, *, policy='ipc'):
        errors = [None, None]

        def worker(rank):
            self.active.rank = rank
            try:
                with ipc_row_sum(rank, _HostBuffer.device, policy) as reduce:
                    body(rank, reduce)
            except BaseException as exc:
                errors[rank] = exc

        threads = [threading.Thread(target=worker, args=(rank,), daemon=True) for rank in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        assert not any(thread.is_alive() for thread in threads)
        assert not any(isinstance(exc, (AssertionError, threading.BrokenBarrierError)) for exc in errors), errors
        return errors


def test_ipc_host_checks_full_length_before_any_read(monkeypatch):
    host = _HostIPC(monkeypatch)

    def body(rank, reduce):
        reduce(_HostBuffer([rank + 1] * (32 + rank)))

    errors = host.run(body)
    assert all(isinstance(exc, RuntimeError) and 'protocol disagreement' in str(exc) for exc in errors)
    assert not any(event[0] == 'read' for event in host.events)
    assert {event for event in host.events if event[0] == 'free'} == {('free', 0), ('free', 1)}


def test_ipc_host_sums_tail_and_reuses_slot_only_after_both_waits(monkeypatch):
    host = _HostIPC(monkeypatch)

    def body(rank, reduce):
        value = _HostBuffer([rank + 1] * 32 + [2 * (rank + 1)] * 13)
        assert reduce(value) is value
        assert list(value.array) == [3] * 32 + [6] * 13

    assert host.run(body) == [None, None]
    assert all(host.events.index(('wait', r, 0)) < host.events.index(('publish', p, 0, 13))
               for r in range(2) for p in range(2))


@pytest.mark.parametrize('fault', ('publish', 'read', 'body'))
def test_ipc_host_drains_failed_generation_and_notifies_peer(monkeypatch, fault):
    host = _HostIPC(monkeypatch)
    host.fail = fault

    def body(rank, reduce):
        reduce(_HostBuffer([rank + 1] * 16))
        if fault == 'body' and rank == 0:
            raise RuntimeError('injected body failure')
        if rank == 1:
            reduce(_HostBuffer([rank + 1] * 16))

    errors = host.run(body)
    assert all(isinstance(exc, RuntimeError) and 'injected' in str(exc) for exc in errors)
    assert 'peer stopped' in str(errors[1])
    if fault == 'publish':
        assert not any(event[0] == 'read' for event in host.events)
    for rank in range(2):
        assert host.events.index(('wait', rank, 0)) < host.events.index(('close', rank))
        assert all(host.events.index(('close', peer)) < host.events.index(('free', rank)) for peer in range(2))


@pytest.mark.parametrize('fault', ('wait', 'close', 'control'))
def test_ipc_host_retains_exports_without_close_confirmation(monkeypatch, fault):
    host = _HostIPC(monkeypatch)
    host.fail = fault

    def body(rank, reduce):
        reduce(_HostBuffer([rank + 1] * 16))

    errors = host.run(body)
    diagnostic = 'control connection lost' if fault == 'control' else f'CUDA IPC {fault}'
    assert all(isinstance(exc, RuntimeError) and diagnostic in str(exc) for exc in errors)
    assert not any(event[0] == 'free' for event in host.events)
    assert all(('destroy', rank) in host.events for rank in range(2))
    if fault == 'wait':
        assert ('close', 0) not in host.events
    if fault == 'control':
        assert not any(event[0] == 'exchange' and isinstance(event[2], tuple) and event[2][0] in ('stop', 'closed')
                       for event in host.events)


def test_ipc_host_partial_open_unmaps_before_auto_fallback(monkeypatch):
    host = _HostIPC(monkeypatch)
    host.fail = 'open'

    def body(rank, reduce):
        assert reduce is None and not any(host.mapped)
        assert ('free', rank) in host.events

    assert host.run(body, policy='auto') == [None, None]


def _cuda_ipc_worker(rank, rendezvous):
    import torch.distributed as dist

    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    ipc_module.IPC_CHUNK_ELEMENTS = 16
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        value = torch.full((45,), rank + 1.0, device=device)
        value[-13:] *= 2
        with ipc_row_sum(rank, device, 'ipc') as reduce:
            reduce(value)
        torch.testing.assert_close(value, torch.tensor([3.0] * 32 + [6.0] * 13, device=device))

        mismatched = torch.full((32 + rank,), rank + 1.0, device=device)
        with pytest.raises(RuntimeError, match='protocol disagreement'):
            with ipc_row_sum(rank, device, 'ipc') as reduce:
                reduce(mismatched)
        torch.testing.assert_close(mismatched, torch.full_like(mismatched, rank + 1))

        with pytest.raises(RuntimeError, match='injected body failure'):
            with ipc_row_sum(rank, device, 'ipc') as reduce:
                reduce(value)
                if rank == 0:
                    raise RuntimeError('injected body failure')
                reduce(value)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get('A3_TEST_CUDA_IPC') != '1', reason='requires an assigned SM80 NVLink pair')
def test_ipc_cuda_tail_mismatch_and_abort(tmp_path):
    from a3.gpu_ready import require_allocated_a100

    require_allocated_a100()
    torch.multiprocessing.spawn(_cuda_ipc_worker, args=((tmp_path / 'ipc-rendezvous').as_uri(),), nprocs=2)
