"""Pure-Python Zero-RAG CPU rule enumerator for ARC grids with hard timeout and abstention."""
from __future__ import annotations

import time
from collections import Counter, deque
from typing import Any, Callable, Sequence

Grid = list[list[int]]
TransformFn = Callable[[Grid], Grid | None]


def _copy_grid(grid: Sequence[Sequence[int]]) -> Grid:
    return [list(row) for row in grid]


def _is_valid_grid(grid: Any) -> bool:
    if not isinstance(grid, list) or not grid:
        return False
    w = len(grid[0]) if isinstance(grid[0], list) else 0
    if w == 0:
        return False
    return all(isinstance(row, list) and len(row) == w for row in grid)


def _rot90(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def _rot180(g: Grid) -> Grid:
    return [row[::-1] for row in g[::-1]]


def _rot270(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[r][w - 1 - c] for r in range(h)] for c in range(w)]


def _fliph(g: Grid) -> Grid:
    return [row[::-1] for row in g]


def _flipv(g: Grid) -> Grid:
    return [row[:] for row in g[::-1]]


def _transpose(g: Grid) -> Grid:
    h, w = len(g), len(g[0])
    return [[g[r][c] for r in range(h)] for c in range(w)]


def _antitranspose(g: Grid) -> Grid:
    return _rot90(_flipv(g))


D4_OPS: tuple[tuple[str, TransformFn], ...] = (
    ("d4_id", _copy_grid),
    ("d4_rot90", _rot90),
    ("d4_rot180", _rot180),
    ("d4_rot270", _rot270),
    ("d4_fliph", _fliph),
    ("d4_flipv", _flipv),
    ("d4_transpose", _transpose),
    ("d4_antitranspose", _antitranspose),
)


def apply_d4(grid: Sequence[Sequence[int]], op: str) -> Grid:
    g = _copy_grid(grid)
    for name, fn in D4_OPS:
        if name == op or name == f"d4_{op}":
            out = fn(g)
            assert out is not None
            return out
    raise ValueError(f"Unknown D4 op: {op!r}")


def _mode_color(g: Grid) -> int:
    counts = Counter(cell for row in g for cell in row)
    return counts.most_common(1)[0][0]


def _bbox_crop_fn(bg_color: int | None) -> TransformFn:
    def _fn(g: Grid) -> Grid | None:
        bg = _mode_color(g) if bg_color is None else bg_color
        h, w = len(g), len(g[0])
        rs: list[int] = []
        cs: list[int] = []
        for r in range(h):
            for c in range(w):
                if g[r][c] != bg:
                    rs.append(r)
                    cs.append(c)
        if not rs:
            return None
        r0, r1 = min(rs), max(rs)
        c0, c1 = min(cs), max(cs)
        return [row[c0 : c1 + 1] for row in g[r0 : r1 + 1]]

    return _fn


def _single_color_bbox_fn(color: int) -> TransformFn:
    def _fn(g: Grid) -> Grid | None:
        h, w = len(g), len(g[0])
        rs: list[int] = []
        cs: list[int] = []
        for r in range(h):
            for c in range(w):
                if g[r][c] == color:
                    rs.append(r)
                    cs.append(c)
        if not rs:
            return None
        r0, r1 = min(rs), max(rs)
        c0, c1 = min(cs), max(cs)
        return [row[c0 : c1 + 1] for row in g[r0 : r1 + 1]]

    return _fn


def _upscale_fn(k: int) -> TransformFn:
    def _fn(g: Grid) -> Grid:
        out: Grid = []
        for row in g:
            expanded = []
            for cell in row:
                expanded.extend([cell] * k)
            for _ in range(k):
                out.append(expanded[:])
        return out

    return _fn


def _downscale_fn(k: int) -> TransformFn:
    def _fn(g: Grid) -> Grid | None:
        h, w = len(g), len(g[0])
        if h % k != 0 or w % k != 0 or h < k or w < k:
            return None
        out: Grid = []
        for r in range(0, h, k):
            out_row: list[int] = []
            for c in range(0, w, k):
                val = g[r][c]
                for dr in range(k):
                    for dc in range(k):
                        if g[r + dr][c + dc] != val:
                            return None
                out_row.append(val)
            out.append(out_row)
        return out

    return _fn


def _tile_fn(rh: int, rw: int) -> TransformFn:
    def _fn(g: Grid) -> Grid:
        out: Grid = []
        for _ in range(rh):
            for row in g:
                out.append(row * rw)
        return out

    return _fn


def _mirror_tile_fn(mode: str) -> TransformFn:
    def _fn(g: Grid) -> Grid:
        if mode == "h":
            return [row + row[::-1] for row in g]
        if mode == "v":
            return [row[:] for row in g] + [row[:] for row in g[::-1]]
        top = [row + row[::-1] for row in g]
        return top + [row[:] for row in top[::-1]]

    return _fn


def _cc_extract_fn(pick: str, *, same_color: bool, bg_zero: bool) -> TransformFn:
    def _fn(g: Grid) -> Grid | None:
        bg = 0 if bg_zero else _mode_color(g)
        h, w = len(g), len(g[0])
        visited = [[False] * w for _ in range(h)]
        comps: list[list[tuple[int, int]]] = []
        for r in range(h):
            for c in range(w):
                if visited[r][c] or g[r][c] == bg:
                    continue
                target_color = g[r][c]
                q = deque([(r, c)])
                visited[r][c] = True
                cells: list[tuple[int, int]] = []
                while q:
                    cr, cc = q.popleft()
                    cells.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc]:
                            if g[nr][nc] == bg:
                                continue
                            if same_color and g[nr][nc] != target_color:
                                continue
                            visited[nr][nc] = True
                            q.append((nr, nc))
                comps.append(cells)
        if not comps:
            return None
        chosen = max(comps, key=len) if pick == "largest" else min(comps, key=len)
        r0 = min(r for r, _ in chosen)
        r1 = max(r for r, _ in chosen)
        c0 = min(c for _, c in chosen)
        c1 = max(c for _, c in chosen)
        out = [[bg] * (c1 - c0 + 1) for _ in range(r1 - r0 + 1)]
        for r, c in chosen:
            out[r - r0][c - c0] = g[r][c]
        return out

    return _fn


def _learn_color_remap(pairs: Sequence[tuple[Grid, Grid]]) -> dict[int, int] | None:
    mapping: dict[int, int] = {}
    for inp, out in pairs:
        if len(inp) != len(out) or len(inp[0]) != len(out[0]):
            return None
        for r in range(len(inp)):
            for c in range(len(inp[0])):
                src, dst = inp[r][c], out[r][c]
                if src in mapping:
                    if mapping[src] != dst:
                        return None
                else:
                    mapping[src] = dst
    return mapping


def _apply_remap(g: Grid, mapping: dict[int, int]) -> Grid | None:
    out: Grid = []
    for row in g:
        new_row: list[int] = []
        for cell in row:
            if cell not in mapping:
                return None
            new_row.append(mapping[cell])
        out.append(new_row)
    return out


def solve_arc_cpu(
    train_pairs: Sequence[tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]],
    test_input: Sequence[Sequence[int]],
    *,
    budget_ms: float = 50.0,
) -> dict[str, Any] | None:
    """Enumerate simple exact ARC rules on train_pairs; abstain on ambiguity or timeout."""
    if not train_pairs or not _is_valid_grid(list(map(list, test_input))):
        return None
    pairs = [(_copy_grid(inp), _copy_grid(out)) for inp, out in train_pairs]
    if any(not _is_valid_grid(i) or not _is_valid_grid(o) for i, o in pairs):
        return None
    t_in = _copy_grid(test_input)

    started = time.monotonic()
    deadline = started + max(0.001, budget_ms / 1000.0)
    checked = 0

    def _eval_tier(tier: int, candidates: Sequence[tuple[str, TransformFn]]) -> tuple[dict[str, Any] | None, bool]:
        """Returns (result_or_none, timed_out_or_ambiguous_stop)."""
        nonlocal checked
        matches: list[tuple[str, Grid]] = []
        for name, fn in candidates:
            if time.monotonic() >= deadline:
                return None, True
            checked += 1
            ok = True
            for inp, expected in pairs:
                got = fn(inp)
                if got is None or got != expected:
                    ok = False
                    break
            if not ok:
                continue
            test_out = fn(t_in)
            if test_out is None or not _is_valid_grid(test_out):
                continue
            matches.append((name, test_out))

        if not matches:
            return None, False
        # Ambiguity guard: abstain if matching rules in the same lowest tier disagree on test_input.
        first_out = matches[0][1]
        if any(out != first_out for _, out in matches[1:]):
            return None, True
        elapsed_ms = (time.monotonic() - started) * 1000.0
        return {
            "output": first_out,
            "rule": matches[0][0],
            "tier": tier,
            "elapsed_ms": round(elapsed_ms, 3),
            "candidates_checked": checked,
        }, True

    # Tier 1: D4 symmetries.
    res, stop = _eval_tier(1, D4_OPS)
    if stop:
        return res

    # Tier 2: Consistent color remapping.
    remap = _learn_color_remap(pairs)
    if remap is not None:
        res, stop = _eval_tier(2, [("color_remap", lambda g, m=remap: _apply_remap(g, m))])
        if stop:
            return res

    # Tier 3: Upscale / Downscale / Tile / Mirror-tile.
    scale_ops: list[tuple[str, TransformFn]] = [
        ("upscale_2", _upscale_fn(2)),
        ("upscale_3", _upscale_fn(3)),
        ("upscale_4", _upscale_fn(4)),
        ("downscale_2", _downscale_fn(2)),
        ("downscale_3", _downscale_fn(3)),
        ("tile_2x2", _tile_fn(2, 2)),
        ("tile_1x2", _tile_fn(1, 2)),
        ("tile_2x1", _tile_fn(2, 1)),
        ("tile_3x3", _tile_fn(3, 3)),
        ("mirror_h", _mirror_tile_fn("h")),
        ("mirror_v", _mirror_tile_fn("v")),
        ("mirror_hv", _mirror_tile_fn("hv")),
    ]
    res, stop = _eval_tier(3, scale_ops)
    if stop:
        return res

    # Tier 4: BBox crop & connected-component extract.
    colors_in_all = set(c for row in pairs[0][0] for c in row)
    for inp, _ in pairs[1:]:
        colors_in_all &= {c for row in inp for c in row}
    crop_ops: list[tuple[str, TransformFn]] = [
        ("crop_non_mode", _bbox_crop_fn(None)),
        ("crop_non_zero", _bbox_crop_fn(0)),
    ]
    for col in sorted(colors_in_all):
        crop_ops.append((f"crop_color_{col}", _single_color_bbox_fn(col)))
    for pick in ("largest", "smallest"):
        for same_color in (False, True):
            for bg_zero in (True, False):
                label = f"cc_{pick}_{'same' if same_color else 'any'}_{'bg0' if bg_zero else 'bgm'}"
                crop_ops.append((label, _cc_extract_fn(pick, same_color=same_color, bg_zero=bg_zero)))
    res, stop = _eval_tier(4, crop_ops)
    if stop:
        return res

    # Tier 5: Simple 2-step compositions (D4 + remap, crop + D4, scale + remap, cc_largest + D4).
    if time.monotonic() >= deadline:
        return None
    comp_ops: list[tuple[str, TransformFn]] = []
    # 5a. D4 + learned color remap.
    for dname, dfn in D4_OPS:
        if dname == "d4_id":
            continue
        transformed_pairs = [(dfn(i), o) for i, o in pairs]
        if any(tp[0] is None for tp in transformed_pairs):
            continue
        m = _learn_color_remap(transformed_pairs)  # type: ignore[arg-type]
        if m is not None:
            comp_ops.append((f"{dname}+color_remap", lambda g, f=dfn, mp=m: _apply_remap(f(g), mp) if f(g) is not None else None))

    # 5b. Scale + learned color remap.
    for sname, sfn in scale_ops:
        transformed_pairs = [(sfn(i), o) for i, o in pairs]
        if any(tp[0] is None for tp in transformed_pairs):
            continue
        m = _learn_color_remap(transformed_pairs)  # type: ignore[arg-type]
        if m is not None:
            comp_ops.append((f"{sname}+color_remap", lambda g, f=sfn, mp=m: _apply_remap(f(g), mp) if f(g) is not None else None))

    # 5c. Crop + D4 and Crop + color_remap.
    base_crops: list[tuple[str, TransformFn]] = [
        ("crop_non_mode", _bbox_crop_fn(None)),
        ("crop_non_zero", _bbox_crop_fn(0)),
        ("cc_largest_any_bg0", _cc_extract_fn("largest", same_color=False, bg_zero=True)),
        ("cc_largest_same_bg0", _cc_extract_fn("largest", same_color=True, bg_zero=True)),
    ]
    for cname, cfn in base_crops:
        cropped = [(cfn(i), o) for i, o in pairs]
        if any(cp[0] is None for cp in cropped):
            continue
        for dname, dfn in D4_OPS:
            if dname != "d4_id":
                comp_ops.append((f"{cname}+{dname}", lambda g, f1=cfn, f2=dfn: f2(f1(g)) if f1(g) is not None else None))
        m = _learn_color_remap(cropped)  # type: ignore[arg-type]
        if m is not None:
            comp_ops.append((f"{cname}+color_remap", lambda g, f1=cfn, mp=m: _apply_remap(f1(g), mp) if f1(g) is not None else None))

    res, stop = _eval_tier(5, comp_ops)
    if stop:
        return res
    return None
