import queue
import threading

import pytest
import torch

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
