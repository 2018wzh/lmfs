"""Two-stage, eight-layer GeLU MLP with explicit forward and backward."""

import torch
import torch.distributed as dist


PP_NAMES = tuple(f'linears.{i}.weight' for i in range(8))


def microbatch_slices(batch: int, num_micro_batches: int) -> tuple[slice, ...]:
    """Split a positive batch into ordered nonempty slices, larger slices first."""
    if batch <= 0 or num_micro_batches <= 0:
        raise ValueError('batch and num_micro_batches must be positive')
    count = min(batch, num_micro_batches)
    rows, extra = divmod(batch, count)
    start = 0
    slices = []
    for i in range(count):
        stop = start + rows + (i < extra)
        slices.append(slice(start, stop))
        start = stop
    return tuple(slices)


def _pp_forward(x, weights_t, ops):
    tape = []
    for weight_t in weights_t:
        z, activated = ops.linear_gelu(x, weight_t)
        tape.append((x, z))
        x = activated
    return x, tape


def _pp_backward(dy, tape, weights, grads, ops, defer_weights):
    deferred = [] if defer_weights else None
    for i in range(len(weights) - 1, -1, -1):
        x, z = tape[i]
        dz, dz_t = ops.gelu_backward_pair(z, dy)
        dy = ops.mm(dz, weights[i], 'dx')
        if deferred is None:
            ops.addmm(grads[i], dz_t, x, 'dw')
        else:
            deferred.append((grads[i], dz_t, x))
    return dy, deferred


def _pp_accumulate(ops, deferred):
    if deferred is not None:
        for dst, dz_t, x in deferred:
            ops.addmm(dst, dz_t, x, 'dw')


def _pp_exchange(rank, send, receive, ops, deferred=None):
    peer = 1 - rank
    transfers = []
    if send is not None:
        send = send.contiguous()
        transfers.append(dist.P2POp(dist.isend, send, peer))
    if receive is not None:
        transfers.append(dist.P2POp(dist.irecv, receive, peer))
    # Both ranks post F before B when the two directions share a clock.
    if rank == 1:
        transfers.reverse()
    requests = dist.batch_isend_irecv(transfers)
    _pp_accumulate(ops, deferred)
    for request in requests:
        request.wait()


def pp_forward_backward(
    rank, batch, width, weights, microbatches, ops, *, device, x=None,
    collect=False, schedule='1f1b', seed=0, check_finite=False,
):
    """Run one step; return rank 1's output, rank 0's dX, and local dW by name."""
    slices = microbatch_slices(batch, microbatches)
    if schedule not in ('1f1b', 'gpipe', 'bw_priority'):
        raise ValueError(f'unknown pipeline schedule: {schedule!r}')
    defer_weights = schedule == 'bw_priority'
    count = len(slices)
    max_rows = slices[0].stop
    tensor_kwargs = {'device': device, 'dtype': torch.float32}
    receive_slots = tuple(torch.empty((max_rows, width), **tensor_kwargs) for _ in range(min(count, 2)))
    finite = torch.ones((), dtype=torch.int32, device=device) if check_finite else None
    weights_t = tuple(w.T for w in weights)
    grads = tuple(torch.zeros_like(w) for w in weights)
    if count > 1:
        # A column scale of W.T is a row scale of W. Encode each orientation
        # separately; reuse across microbatches, never across worker calls.
        weights_t = tuple(ops.prepare_rhs(wt, 'forward') for wt in weights_t)
        weights = tuple(ops.prepare_rhs(w, 'dx') for w in weights)
    out = torch.empty((batch, width), **tensor_kwargs) if rank == 1 and collect else None
    dx = torch.empty((batch, width), **tensor_kwargs) if rank == 0 and collect else None
    upstream = torch.full((max_rows, width), 1000., **tensor_kwargs) if rank == 1 else None
    generator = torch.Generator(device=device).manual_seed(seed) if rank == 0 and x is None else None

    def receive(i):
        part = slices[i]
        return receive_slots[i % 2][:part.stop - part.start]

    def forward(i, activation=None):
        part = slices[i]
        if rank == 0:
            if x is None:
                activation = torch.randn((part.stop - part.start, width), generator=generator, **tensor_kwargs)
            else:
                activation = x[part].to(device)
        value, tape = _pp_forward(activation, weights_t, ops)
        if out is not None:
            out[part].copy_(value)
        if finite is not None and rank == 1:
            finite.bitwise_and_(torch.isfinite(value).all())
        return (value if rank == 0 else None), tape

    def backward(i, tape, dy=None):
        part = slices[i]
        if rank == 1:
            dy = upstream[:part.stop - part.start]
        boundary, deferred = _pp_backward(dy, tape, weights, grads, ops, defer_weights)
        if dx is not None:
            dx[part].copy_(boundary)
        if finite is not None and rank == 0:
            finite.bitwise_and_(torch.isfinite(boundary).all())
        return (boundary if rank == 1 else None), deferred

    if schedule == 'gpipe':
        # Fill and drain groups of at most two, keeping both receive slots live.
        for start in range(0, count, 2):
            group = range(start, min(start + 2, count))
            tapes = []
            for i in group:
                if rank == 0:
                    value, tape = forward(i)
                    _pp_exchange(rank, value, None, ops)
                    del value
                else:
                    activation = receive(i)
                    _pp_exchange(rank, None, activation, ops)
                    _, tape = forward(i, activation)
                tapes.append(tape)
                del tape
            for i in reversed(group):
                if rank == 0:
                    gradient = receive(i)
                    _pp_exchange(rank, None, gradient, ops)
                    backward(i, tapes.pop(), gradient)
                else:
                    gradient, _ = backward(i, tapes.pop())
                    _pp_exchange(rank, gradient, None, ops)
                    del gradient
    elif rank == 0:
        value, tape = forward(0)
        _pp_exchange(rank, value, None, ops)
        del value
        deferred = None
        for i in range(count - 1):
            value, next_tape = forward(i + 1)
            gradient = receive(i)
            # A deferred B(i-1) weight update can run while F(i+1)/B(i) travel.
            _pp_exchange(rank, value, gradient, ops, deferred)
            del value, deferred
            _, deferred = backward(i, tape, gradient)
            tape = next_tape
        gradient = receive(count - 1)
        _pp_exchange(rank, None, gradient, ops, deferred)
        del deferred
        _, deferred = backward(count - 1, tape, gradient)
        _pp_accumulate(ops, deferred)
    else:
        activation = receive(0)
        _pp_exchange(rank, None, activation, ops)
        for i in range(count):
            _, tape = forward(i, activation)
            gradient, deferred = backward(i, tape)
            del tape
            activation = receive(i + 1) if i + 1 < count else None
            # Send the boundary gradient before doing local dW in bw_priority.
            _pp_exchange(rank, gradient, activation, ops, deferred)
            del gradient, deferred

    if finite is not None:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError('nonfinite pipeline output or input gradient')

    return out, dx, dict(zip(PP_NAMES[4 * rank:4 * (rank + 1)], grads))
