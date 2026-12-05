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


def _pp_accumulate(ops, group, dw_ordered):
    if group is None:
        return
    if len(group) == 1:
        for dst, dz_t, x in group[0]:
            ops.addmm(dst, dz_t, x, 'dw')
        return
    if dw_ordered:
        # Give uniform windows to the kernel without packing. Preserve each
        # microbatch's rounding point for irregular windows and plain ops.
        window = getattr(ops, 'accumulate_dw_window', None)
        rows = group[0][0][2].shape[0]
        if window is None or any(batch[0][2].shape[0] != rows for batch in group[1:]):
            for batch in group:
                for dst, dz_t, x in batch:
                    ops.addmm(dst, dz_t, x, 'dw')
        else:
            for layer in zip(*group):
                window(layer[0][0], tuple((dz_t, x) for _, dz_t, x in layer))
        return
    # For each layer, [dZ0.T | dZ1.T | ...] @ [X0; X1; ...]. Pack only
    # real rows, one layer at a time; add directly into the persistent dW.
    for layer in zip(*group):
        dst = layer[0][0]
        ops.addmm(dst, torch.cat([dz_t for _, dz_t, _ in layer], dim=1),
                  torch.cat([x for _, _, x in layer], dim=0), 'dw')


def _pp_exchange(rank, send, receive, ops, deferred=None, dw_ordered=False):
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
    _pp_accumulate(ops, deferred, dw_ordered)
    for request in requests:
        request.wait()


def pp_forward_backward(
    rank, batch, width, weights, microbatches, ops, *, device, x=None,
    collect=False, schedule='1f1b', seed=0, check_finite=False, dw_group=1, dw_ordered=False,
):
    """Run one step; return rank 1's output, rank 0's dX, and local dW by name.

    bw_priority separates dX and dW (Qi et al., ICLR 2024). Here dw_group
    amortizes each layer's dW update (1 GiB at width 16384 in FP32) over
    adjacent microbatches without delaying the boundary gradient.
    dw_ordered preserves microbatch update order instead of concatenating K.
    """
    slices = microbatch_slices(batch, microbatches)
    if schedule not in ('1f1b', 'gpipe', 'bw_priority'):
        raise ValueError(f'unknown pipeline schedule: {schedule!r}')
    defer_weights = schedule == 'bw_priority'
    if type(dw_group) is not int or dw_group not in (1, 2, 4, 8, 16, 32):
        raise ValueError('dw_group must be 1, 2, 4, 8, 16, or 32')
    if dw_group > 1 and not defer_weights:
        raise ValueError('dw_group > 1 requires bw_priority')
    pending = []
    count = len(slices)
    max_rows = slices[0].stop
    tensor_kwargs = {'device': device, 'dtype': torch.float32}
    # Rank 1's first-layer X aliases the receive slot until dW consumes it.
    # Slots i .. i+dw_group-1 hold the window; the next irecv is posted in
    # slot i+dw_group before dW starts. One spare slot keeps them disjoint.
    slot_count = min(count, dw_group + 1 if rank == 1 else 2)
    receive_slots = tuple(torch.empty((max_rows, width), **tensor_kwargs) for _ in range(slot_count))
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
        return receive_slots[i % slot_count][:part.stop - part.start]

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
        nonlocal pending
        part = slices[i]
        if rank == 1:
            dy = upstream[:part.stop - part.start]
        boundary, deferred = _pp_backward(dy, tape, weights, grads, ops, defer_weights)
        if dx is not None:
            dx[part].copy_(boundary)
        if finite is not None and rank == 0:
            finite.bitwise_and_(torch.isfinite(boundary).all())
        group = None
        if deferred is not None:
            pending.append(deferred)
            if len(pending) == dw_group or i + 1 == count:
                group, pending = pending, []
        return (boundary if rank == 1 else None), group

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
            _pp_exchange(rank, value, gradient, ops, deferred, dw_ordered)
            del value, deferred
            _, deferred = backward(i, tape, gradient)
            tape = next_tape
        gradient = receive(count - 1)
        _pp_exchange(rank, None, gradient, ops, deferred, dw_ordered)
        del deferred
        _, deferred = backward(count - 1, tape, gradient)
        _pp_accumulate(ops, deferred, dw_ordered)
    else:
        activation = receive(0)
        _pp_exchange(rank, None, activation, ops)
        for i in range(count):
            _, tape = forward(i, activation)
            gradient, deferred = backward(i, tape)
            del tape
            activation = receive(i + 1) if i + 1 < count else None
            # Send the boundary gradient before doing local dW in bw_priority.
            _pp_exchange(rank, gradient, activation, ops, deferred, dw_ordered)
            del gradient, deferred

    if finite is not None:
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError('nonfinite pipeline output or input gradient')

    return out, dx, dict(zip(PP_NAMES[4 * rank:4 * (rank + 1)], grads))
