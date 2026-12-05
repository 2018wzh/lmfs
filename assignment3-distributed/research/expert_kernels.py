"""Grouped BF16 MoE projections over packed routes and independent FP32 leaves."""

from functools import lru_cache

import torch


_ROW_TILE = 32
_COL_TILE = 64


def _ceil(n, block):
    return (n + block - 1) // block


def pointer_table(leaves):
    # Each group is one projection's masters, in expert order. Optimizer steps
    # and checkpoint loads write into these leaves without changing addresses.
    return torch.tensor([leaf.data_ptr() for leaf in leaves], dtype=torch.int64, device=leaves[0].device)


def grouped_experts(x, routes, offsets, weights, pointers, leaves):
    save = torch.is_grad_enabled() and (x.requires_grad or weights.requires_grad
                                        or any(leaf.requires_grad for leaf in leaves))
    return _GroupedExperts.apply(x, routes, offsets, weights, pointers, save, *leaves)


class _GroupedExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, routes, offsets, weights, pointers, save, *leaves):
        kernels = _expert_jit()
        tokens, width = x.shape
        hidden = leaves[0].shape[0]
        experts = offsets.numel() - 1
        n_routes = routes.numel()
        active = x.new_empty((n_routes, width), dtype=torch.bfloat16)
        inverse = routes.new_empty((n_routes,), dtype=torch.int32)
        ends = offsets.new_empty((experts,))
        activated = active.new_empty((n_routes, hidden))
        # Gate and up are consumed by the fused nonlinearity, not exposed as
        # BF16 projection outputs. Save the same accumulators used by SwiGLU.
        gate = torch.empty_like(activated, dtype=torch.float32) if save else activated
        up = torch.empty_like(gate) if save else activated
        branch = torch.empty_like(active)
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        with torch.cuda.device(x.device):
            kernels['pack'][(n_routes,)](x, routes, active, inverse, *x.stride(), width, _pow2(width))
            kernels['tile_ends'][(1,)](offsets, ends, experts, _ROW_TILE)
            _row_mm(kernels, 'gate_up', offsets, ends, pointers, active, active,
                    gate, up, activated, up, hidden, width, save)
            _row_mm(kernels, 'down', offsets, ends, pointers, activated, activated,
                    gate, up, branch, up, width, hidden, False)
            kernels['unpack'][(tokens,)](branch, inverse, weights, out, width, _pow2(width), True)
        if save:
            # Saving the real leaves also applies autograd's version checks to
            # dereferences through the pointer table during backward.
            ctx.save_for_backward(offsets, ends, inverse, weights, pointers, active, activated, gate, up,
                                  branch if ctx.needs_input_grad[3] else None, *leaves)
            ctx.input_dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, dy):
        offsets, ends, inverse, weights, pointers, active, activated, gate, up, branch, *leaves = ctx.saved_tensors
        kernels = _expert_jit()
        tokens, width = dy.shape
        hidden = gate.shape[1]
        experts = offsets.numel() - 1
        dx_needed, _, _, dw_route_needed, _, _, *needs = ctx.needs_input_grad
        mask = sum(int(need) << i for i, need in enumerate(needs))
        branch_grad_needed = dx_needed or bool(mask)
        routes_grad = torch.empty_like(weights) if dw_route_needed else None
        dy_branch = torch.empty_like(active, dtype=torch.float32) if branch_grad_needed else None
        dx = None
        d_leaves = (None,) * len(leaves)
        with torch.cuda.device(dy.device):
            kernels['unpack_backward'][(tokens,)](
                branch, inverse, weights, dy, dy_branch, routes_grad, *dy.stride(),
                width, _pow2(width), branch_grad_needed, dw_route_needed,
            )
            if dx_needed or mask & ((1 << (2 * experts)) - 1):
                dgate, dup = torch.empty_like(gate), torch.empty_like(up)
                _row_mm(kernels, 'swiglu_dx', offsets, ends, pointers, dy_branch, dy_branch,
                        gate, up, dgate, dup, hidden, width, False)
            else:
                dgate = dup = None
            if dx_needed:
                # Accumulate both projection and route contributions before the
                # single cast to the input gradient dtype.
                dx_sorted = active.new_empty(active.shape, dtype=torch.float32)
                _row_mm(kernels, 'gate_up_dx', offsets, ends, pointers, dgate, dup,
                        gate, up, dx_sorted, dup, width, hidden, False)
                dx = dx_sorted.new_empty((tokens, width), dtype=ctx.input_dtype)
                kernels['unpack'][(tokens,)](dx_sorted, inverse, weights, dx, width, _pow2(width), False)
            if mask:
                bank = dy.new_empty((3 * experts, hidden * width), dtype=torch.float32)
                kernels['weight_grad'][(_ceil(hidden, 32) * _ceil(width, 32), 3 * experts)](
                    gate if dgate is None else dgate, up if dup is None else dup,
                    dy_branch, active, activated, bank, offsets, width, hidden, experts, mask,
                )
                d_leaves = tuple(bank[i].view_as(leaf) if need else None
                                 for i, (leaf, need) in enumerate(zip(leaves, needs)))
        return dx, None, None, routes_grad, None, None, *d_leaves


def _pow2(n):
    return 1 << (n - 1).bit_length()


def _row_mm(kernels, kind, offsets, ends, pointers, x, other, gate, up, out, second, n, k, save):
    experts = offsets.numel() - 1
    # Sum of per-expert ceilings is at most ceil(routes / tile) + experts - 1.
    grid = (_ceil(x.size(0), _ROW_TILE) + experts - 1, _ceil(n, _COL_TILE))
    kernels['row_mm'][grid](offsets, ends, pointers, x, other, gate, up, out, second,
                            n, k, experts, kind, save, _ROW_TILE, _COL_TILE, num_warps=4)


@lru_cache(maxsize=1)
def _expert_jit():
    global _expert_tl, _expert_grad_dot, _expert_weight_tile
    import triton
    import triton.language as _expert_tl

    @triton.jit
    def pack(X, ROUTES, ACTIVE, INVERSE, S0: _expert_tl.constexpr, S1: _expert_tl.constexpr,
             D: _expert_tl.constexpr, BLOCK: _expert_tl.constexpr):
        row = _expert_tl.program_id(0)
        d = _expert_tl.arange(0, BLOCK)
        slot = _expert_tl.load(ROUTES + row)
        x = _expert_tl.load(X + (slot // 2) * S0 + d * S1, d < D, 0)
        _expert_tl.store(ACTIVE + row.to(_expert_tl.int64) * D + d, x, d < D)
        _expert_tl.store(INVERSE + slot, row)

    @triton.jit
    def unpack(SORTED, INVERSE, WEIGHTS, OUT, D: _expert_tl.constexpr, BLOCK: _expert_tl.constexpr,
               WEIGHTED: _expert_tl.constexpr):
        token = _expert_tl.program_id(0).to(_expert_tl.int64)
        d = _expert_tl.arange(0, BLOCK)
        a = _expert_tl.load(INVERSE + 2 * token).to(_expert_tl.int64)
        b = _expert_tl.load(INVERSE + 2 * token + 1).to(_expert_tl.int64)
        left = _expert_tl.load(SORTED + a * D + d, d < D, 0).to(_expert_tl.float32)
        right = _expert_tl.load(SORTED + b * D + d, d < D, 0).to(_expert_tl.float32)
        if WEIGHTED:
            left *= _expert_tl.load(WEIGHTS + 2 * token)
            right *= _expert_tl.load(WEIGHTS + 2 * token + 1)
        _expert_tl.store(OUT + token * D + d, left + right, d < D)

    @triton.jit
    def unpack_backward(SORTED, INVERSE, WEIGHTS, DY, DSORTED, DWEIGHTS,
                        S0: _expert_tl.constexpr, S1: _expert_tl.constexpr,
                        D: _expert_tl.constexpr, BLOCK: _expert_tl.constexpr,
                        DVALUES: _expert_tl.constexpr, DCOEFF: _expert_tl.constexpr):
        token = _expert_tl.program_id(0).to(_expert_tl.int64)
        d = _expert_tl.arange(0, BLOCK)
        a = _expert_tl.load(INVERSE + 2 * token).to(_expert_tl.int64)
        b = _expert_tl.load(INVERSE + 2 * token + 1).to(_expert_tl.int64)
        dy = _expert_tl.load(DY + token * S0 + d * S1, d < D, 0).to(_expert_tl.float32)
        if DVALUES:
            _expert_tl.store(DSORTED + a * D + d, dy * _expert_tl.load(WEIGHTS + 2 * token), d < D)
            _expert_tl.store(DSORTED + b * D + d, dy * _expert_tl.load(WEIGHTS + 2 * token + 1), d < D)
        if DCOEFF:
            left = _expert_tl.load(SORTED + a * D + d, d < D, 0).to(_expert_tl.float32)
            right = _expert_tl.load(SORTED + b * D + d, d < D, 0).to(_expert_tl.float32)
            _expert_tl.store(DWEIGHTS + 2 * token, _expert_tl.sum(dy * left, 0))
            _expert_tl.store(DWEIGHTS + 2 * token + 1, _expert_tl.sum(dy * right, 0))

    @triton.jit
    def tile_ends(OFFSETS, ENDS, E: _expert_tl.constexpr, BM: _expert_tl.constexpr):
        e = _expert_tl.arange(0, E)
        size = _expert_tl.load(OFFSETS + e + 1) - _expert_tl.load(OFFSETS + e)
        _expert_tl.store(ENDS + e, _expert_tl.cumsum(_expert_tl.cdiv(size, BM)))

    @triton.jit
    def _expert_grad_dot(a, b, acc):
        # a is a transient FP32 cotangent, b already a BF16 operand. The
        # residual recovers the bits a single BF16 cast would discard using
        # a second BF16 tensor-core product and the same FP32 accumulator.
        hi = a.to(_expert_tl.bfloat16)
        lo = (a - hi.to(_expert_tl.float32)).to(_expert_tl.bfloat16)
        acc = _expert_tl.dot(lo, b, acc)
        return _expert_tl.dot(hi, b, acc)

    @triton.jit
    def row_mm(OFFSETS, ENDS, POINTERS, X, OTHER, GATE, UP, OUT, SECOND,
               N: _expert_tl.constexpr, K: _expert_tl.constexpr, E: _expert_tl.constexpr,
               KIND: _expert_tl.constexpr, SAVE: _expert_tl.constexpr,
               BM: _expert_tl.constexpr, BN: _expert_tl.constexpr):
        tile = _expert_tl.program_id(0)
        ends = _expert_tl.load(ENDS + _expert_tl.arange(0, E))
        expert = _expert_tl.sum((tile >= ends).to(_expert_tl.int32), 0)
        if expert < E:
            prev = _expert_tl.load(ENDS + expert - 1, expert > 0, 0)
            start = _expert_tl.load(OFFSETS + expert)
            stop = _expert_tl.load(OFFSETS + expert + 1)
            r = (start + (tile - prev) * BM + _expert_tl.arange(0, BM)).to(_expert_tl.int64)
            c = _expert_tl.program_id(1) * BN + _expert_tl.arange(0, BN)
            k = _expert_tl.arange(0, 32)
            if KIND == 'down' or KIND == 'swiglu_dx':
                w = _expert_tl.load(POINTERS + 2 * E + expert).to(_expert_tl.pointer_type(_expert_tl.float32))
            else:
                w = _expert_tl.load(POINTERS + expert).to(_expert_tl.pointer_type(_expert_tl.float32))
                w2 = _expert_tl.load(POINTERS + E + expert).to(_expert_tl.pointer_type(_expert_tl.float32))
            acc = _expert_tl.full((BM, BN), 0, _expert_tl.float32)
            if KIND == 'gate_up' or KIND == 'gate_up_dx':
                acc2 = _expert_tl.full((BM, BN), 0, _expert_tl.float32)
            for block in range(_expert_tl.cdiv(K, 32)):
                p = block * 32 + k
                x_ptr = r[:, None] * K + p[None, :]
                x_ok = (r[:, None] < stop) & (p[None, :] < K)
                x = _expert_tl.load(X + x_ptr, x_ok, 0)
                w_ok = (p[:, None] < K) & (c[None, :] < N)
                if KIND == 'gate_up' or KIND == 'down':
                    wp = c[None, :] * K + p[:, None]
                else:
                    wp = p[:, None] * N + c[None, :]
                a = _expert_tl.load(w + wp, w_ok, 0).to(_expert_tl.bfloat16)
                if KIND == 'gate_up' or KIND == 'down':
                    acc = _expert_tl.dot(x, a, acc)
                else:
                    acc = _expert_grad_dot(x, a, acc)
                if KIND == 'gate_up' or KIND == 'gate_up_dx':
                    b = _expert_tl.load(w2 + wp, w_ok, 0).to(_expert_tl.bfloat16)
                    if KIND == 'gate_up_dx':
                        v = _expert_tl.load(OTHER + x_ptr, x_ok, 0)
                        acc2 = _expert_grad_dot(v, b, acc2)
                    else:
                        acc2 = _expert_tl.dot(x, b, acc2)
            rc = r[:, None] * N + c[None, :]
            valid = (r[:, None] < stop) & (c[None, :] < N)
            if KIND == 'gate_up':
                if SAVE:
                    _expert_tl.store(GATE + rc, acc, valid)
                    _expert_tl.store(UP + rc, acc2, valid)
                acc = acc * _expert_tl.sigmoid(acc) * acc2
            elif KIND == 'swiglu_dx':
                g = _expert_tl.load(GATE + rc, valid, 0)
                u = _expert_tl.load(UP + rc, valid, 0)
                s = _expert_tl.sigmoid(g)
                h = g * s
                _expert_tl.store(SECOND + rc, acc * h, valid)
                acc = acc * u * (s + h * (1 - s))
            elif KIND == 'gate_up_dx':
                acc += acc2
            _expert_tl.store(OUT + rc, acc, valid)

    @triton.jit
    def _expert_weight_tile(A, B, OUT, start, stop, M: _expert_tl.constexpr, N: _expert_tl.constexpr):
        tile = _expert_tl.program_id(0)
        columns: _expert_tl.constexpr = (N + 31) // 32
        i = tile // columns * 32 + _expert_tl.arange(0, 32)
        j = tile % columns * 32 + _expert_tl.arange(0, 32)
        k = _expert_tl.arange(0, 32)
        acc = _expert_tl.full((32, 32), 0, _expert_tl.float32)
        for block in range(_expert_tl.cdiv(stop - start, 32)):
            p = (start + block * 32 + k).to(_expert_tl.int64)
            a = _expert_tl.load(A + p[:, None] * M + i[None, :], (p[:, None] < stop) & (i[None, :] < M), 0)
            b = _expert_tl.load(B + p[:, None] * N + j[None, :], (p[:, None] < stop) & (j[None, :] < N), 0)
            acc = _expert_grad_dot(a.T, b, acc)
        _expert_tl.store(OUT + i[:, None] * N + j[None, :], acc, (i[:, None] < M) & (j[None, :] < N))

    @triton.jit
    def weight_grad(G, U, DY, X, ACTIVATED, OUT, OFFSETS,
                    D: _expert_tl.constexpr, H: _expert_tl.constexpr, E: _expert_tl.constexpr,
                    GRAD_MASK: _expert_tl.constexpr):
        group = _expert_tl.program_id(1)
        if (GRAD_MASK >> group) & 1:
            projection = group // E
            expert = group % E
            start = _expert_tl.load(OFFSETS + expert)
            stop = _expert_tl.load(OFFSETS + expert + 1)
            out = OUT + group.to(_expert_tl.int64) * (D * H)
            if projection == 2:
                _expert_weight_tile(DY, ACTIVATED, out, start, stop, D, H)
            elif projection == 0:
                _expert_weight_tile(G, X, out, start, stop, H, D)
            else:
                _expert_weight_tile(U, X, out, start, stop, H, D)

    return dict(pack=pack, unpack=unpack, unpack_backward=unpack_backward, tile_ends=tile_ends,
                row_mm=row_mm, weight_grad=weight_grad)
