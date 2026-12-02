"""Manual data parallelism with fixed-order overlapped gradient collectives."""

from collections import deque
from dataclasses import dataclass
from functools import partial

import torch
import torch.distributed as dist


def _unique(params):
    unique, seen = {}, set()
    for name, record in params.items():
        if id(record.tensor) not in seen:
            unique[name] = record
            seen.add(id(record.tensor))
    return unique


def _owners(params, world_size):
    sizes = {name: record.tensor.numel() for name, record in params.items()}
    totals = [0] * world_size
    owners = {}
    for name in sorted(sizes, key=lambda name: (-sizes[name], name)):
        rank = min(range(world_size), key=totals.__getitem__)
        owners[name] = rank
        totals[rank] += sizes[name]
    return owners


@dataclass(frozen=True)
class _Bucket:
    names: tuple
    lanes: tuple
    sizes: tuple
    width: int


def _make_buckets(params, owners, lanes, limit):
    """Batch reverse registration order; each lane has disjoint, complete tensors."""
    names, items, sizes = [], [[] for _ in range(lanes)], [0] * lanes

    def pack():
        return _Bucket(tuple(names), tuple(tuple(lane) for lane in items), tuple(sizes), max(sizes))

    for name, record in reversed(params.items()):
        lane = owners.get(name, 0)
        numel = record.tensor.numel()
        if names and sizes[lane] + numel > limit:
            yield pack()
            names, items, sizes = [], [[] for _ in range(lanes)], [0] * lanes
        names.append(name)
        items[lane].append((name, sizes[lane], numel))
        sizes[lane] += numel
    if names:
        yield pack()


def _square_sum(grad):
    if grad.is_cuda:
        if grad.is_contiguous():
            flat = grad.view(-1)
            return torch.dot(flat, flat)
        return torch.linalg.vector_norm(grad).square()
    # Bound the FP64 conversion to a chunk; torch.dot does not materialize squares.
    flat = grad.reshape(-1)
    accum = torch.zeros((), dtype=torch.float64, device=grad.device)
    for part in flat.split(65536):
        part = part.to(torch.float64)
        accum.add_(torch.dot(part, part))
    return accum


class GradientReducer:
    """Reduce summed leaf gradients once per update and divide by a global count.

    ``finish`` returns (owned gradients, unclipped FP32 device norm). The gradients
    alias leaf accumulators and stay valid until the next backward. NCCL uses a
    bounded ring of staging buffers, independent of the number of buckets in XL.
    """

    def __init__(self, params, *, sharded=False, overlap=True, bucket_bytes=25 << 20):
        if bucket_bytes <= 0:
            raise ValueError('bucket_bytes must be positive')
        self.params = _unique(params)
        self.tensors = {name: record.tensor for name, record in self.params.items()}
        first = next(iter(self.tensors.values()), None)
        self.device = first.device if first is not None else torch.device('cpu')
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        transport = dist.get_backend() if self.world_size > 1 else None
        self.sharded = sharded and self.world_size > 1
        self._native_shards = self.sharded and transport == 'nccl'
        if self.sharded and transport not in ('gloo', 'nccl'):
            raise ValueError('Sharded reduction requires NCCL or Gloo')
        self.backend = ('nccl_reduce_scatter_all_gather' if self._native_shards else
                        'gloo_owner_reduce_broadcast' if self.sharded else
                        f'{transport}_all_reduce' if transport is not None else 'none')
        self.owners = _owners(self.params, self.world_size) if self.sharded else {}
        self.owned = {name: record for name, record in self.params.items()
                      if not self.sharded or self.owners[name] == self.rank}
        lanes = self.world_size if self.sharded else 1
        capacity = max(1, bucket_bytes // (4 * lanes))
        self._buckets = tuple(_make_buckets(self.params, self.owners, lanes, capacity))
        self._depth = 2 if overlap else 1
        self._buffers = [[None, None] for _ in range(self._depth)]
        self._pending = deque()
        self._synthetic = {}
        self._next = 0
        self._armed = False
        self._ready = [0] * len(self._buckets)
        self._hooks = []
        if overlap and self.world_size > 1:
            for i, bucket in enumerate(self._buckets):
                for name in bucket.names:
                    self._hooks.append(self.tensors[name].register_post_accumulate_grad_hook(partial(self._arrived, i)))

    def begin(self):
        if self._pending:
            raise RuntimeError('Complete the previous gradient reduction before begin()')
        self._armed = False
        self._next = 0
        for i in range(len(self._ready)):
            self._ready[i] = 0
        for p in self.tensors.values():
            p.grad = None

    def final_microbatch(self):
        self._armed = bool(self._hooks)

    def _arrived(self, bucket_id, _):
        if not self._armed:
            return
        self._ready[bucket_id] += 1
        # Ranks may build different expert graphs; collectives must still match.
        while self._next < len(self._buckets) and self._ready[self._next] == len(self._buckets[self._next].names):
            self._launch()

    def _buffer(self, slot, kind, size):
        buf = self._buffers[slot][kind]
        if buf is None or buf.numel() < size:
            buf = self._buffers[slot][kind] = torch.empty(size, dtype=torch.float32, device=self.device)
        return buf[:size]

    def _gradient(self, name):
        p = self.tensors[name]
        if p.grad is not None:
            return p.grad
        grad = self._synthetic.get(name)
        if grad is None:
            grad = self._synthetic[name] = torch.zeros_like(p, memory_format=torch.contiguous_format)
        return grad

    def _pack_lane(self, dst, slots, used, *, weights=False):
        for name, offset, size in slots:
            p = self.tensors[name]
            view = dst.narrow(0, offset, size).view(p.shape)
            src = p if weights else p.grad
            if src is None:
                view.zero_()
            else:
                view.copy_(src)
        if used < dst.numel():
            dst[used:].zero_()

    @torch.no_grad()
    def _launch(self):
        if len(self._pending) == self._depth:
            self._retire()
        i = self._next
        self._next += 1
        bucket = self._buckets[i]
        slot = i % self._depth
        if self._native_shards:
            packed = self._buffer(slot, 0, self.world_size * bucket.width).view(self.world_size, bucket.width)
            for rank, slots in enumerate(bucket.lanes):
                self._pack_lane(packed[rank], slots, bucket.sizes[rank])
            out = self._buffer(slot, 1, bucket.width)
            work = dist.reduce_scatter_tensor(out, packed.view(-1), op=dist.ReduceOp.SUM, async_op=True)
            self._pending.append(((work,), out, bucket.lanes[self.rank]))
        elif self.sharded:
            works = []
            for name in bucket.names:
                grad = self._gradient(name)
                if not grad.is_contiguous():
                    grad = self.tensors[name].grad = grad.contiguous()
                works.append(dist.reduce(grad, self.owners[name], op=dist.ReduceOp.SUM, async_op=True))
            self._pending.append((works, None, ()))
        else:
            name = bucket.names[0]
            grad = self.tensors[name].grad
            if len(bucket.names) == 1 and grad is not None and grad.is_contiguous():
                work = dist.all_reduce(grad.view(-1), op=dist.ReduceOp.SUM, async_op=True)
                self._pending.append(((work,), None, ()))
            else:
                flat = self._buffer(slot, 0, bucket.width)
                self._pack_lane(flat, bucket.lanes[0], bucket.width)
                work = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True)
                self._pending.append(((work,), flat, bucket.lanes[0]))

    def _retire(self):
        works, out, slots = self._pending.popleft()
        for work in works:
            work.wait()
        for name, offset, size in slots:
            p = self.tensors[name]
            view = out.narrow(0, offset, size).view(p.shape)
            if p.grad is None:
                self._synthetic[name] = view.clone()
            else:
                p.grad.copy_(view)

    @torch.no_grad()
    def finish(self, denominator):
        """Consume fresh eager or replayed gradients; denominator is already global."""
        if not isinstance(denominator, torch.Tensor) and denominator <= 0:
            raise ValueError('Gradient denominator must be positive')
        self._armed = False
        if self.world_size > 1:
            while self._next < len(self._buckets):
                self._launch()
            while self._pending:
                self._retire()
        if isinstance(denominator, torch.Tensor):
            inv = denominator.to(device=self.device, dtype=torch.float32).reciprocal()
        else:
            inv = 1.0 / denominator
        norm_dtype = torch.float32 if self.device.type == 'cuda' else torch.float64
        square = torch.zeros((), dtype=norm_dtype, device=self.device)
        grads = {}
        for name in self.owned:
            grad = grads[name] = self._gradient(name)
            grad.mul_(inv)
            square.add_(_square_sum(grad))
        if self.sharded:
            dist.all_reduce(square, op=dist.ReduceOp.SUM)
        self._next = 0
        for i in range(len(self._ready)):
            self._ready[i] = 0
        self._synthetic.clear()
        return grads, square.sqrt_().to(torch.float32)

    @torch.no_grad()
    def gather_parameters(self):
        """Publish updated owners' weights in place, preserving every leaf address."""
        if self._native_shards:
            for bucket in self._buckets:
                packed = self._buffer(0, 0, self.world_size * bucket.width).view(self.world_size, bucket.width)
                src = self._buffer(0, 1, bucket.width)
                self._pack_lane(src, bucket.lanes[self.rank], bucket.sizes[self.rank], weights=True)
                dist.all_gather_into_tensor(packed.view(-1), src)
                for rank, slots in enumerate(bucket.lanes):
                    if rank != self.rank:
                        for name, offset, size in slots:
                            p = self.tensors[name]
                            p.copy_(packed[rank].narrow(0, offset, size).view(p.shape))
        elif self.sharded:
            for name, p in self.tensors.items():
                if p.is_contiguous():
                    dist.broadcast(p, self.owners[name])
                else:
                    packed = p.contiguous()
                    dist.broadcast(packed, self.owners[name])
                    p.copy_(packed)

    def close(self):
        self._armed = False
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        with torch.no_grad():
            while self._pending:
                self._retire()
        self._buffers.clear()
