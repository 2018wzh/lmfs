"""Deterministic, leak-free generator for External Diverse ARC-200 benchmark.

Outputs:
  arc_200.jsonl  - 200 puzzles across 16 distinct rule families in exact Dev 28 prompt format.
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import random
from typing import Callable

OUT_DIR = pathlib.Path(__file__).resolve().parent
DEV28_PROMPTS_PATH = (
    OUT_DIR.parents[1] / "lmfs-champ" / "reports" / "qwen4_35b_probe" / "dev28_text_prompts.json"
)

Grid = list[list[int]]
RuleFn = Callable[[Grid], Grid]
GenFn = Callable[[random.Random], Grid]


def clone(g: Grid) -> Grid:
    return [row[:] for row in g]


def make_grid(h: int, w: int, val: int = 0) -> Grid:
    return [[val for _ in range(w)] for _ in range(h)]


def dims(g: Grid) -> tuple[int, int]:
    return len(g), len(g[0])


def valid_grid(g: Grid) -> bool:
    if not g or not g[0]:
        return False
    w = len(g[0])
    if len(g) > 16 or w > 16:
        return False
    return all(len(r) == w and all(isinstance(v, int) and 0 <= v <= 9 for v in r) for r in g)


def rot90(g: Grid) -> Grid:
    h, w = dims(g)
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def rot180(g: Grid) -> Grid:
    return [row[::-1] for row in g[::-1]]


def rot270(g: Grid) -> Grid:
    h, w = dims(g)
    return [[g[r][w - 1 - c] for r in range(h)] for c in range(w)]


def flip_h(g: Grid) -> Grid:
    return [row[::-1] for row in g]


def flip_v(g: Grid) -> Grid:
    return [row[:] for row in g[::-1]]


def transpose(g: Grid) -> Grid:
    h, w = dims(g)
    return [[g[r][c] for r in range(h)] for c in range(w)]


def anti_transpose(g: Grid) -> Grid:
    h, w = dims(g)
    return [[g[h - 1 - r][w - 1 - c] for r in range(h)] for c in range(w)]


def rand_grid(rng: random.Random, h_rng=(4, 7), w_rng=(4, 7), colors=None, bg_prob=0.0) -> Grid:
    h = rng.randint(*h_rng)
    w = rng.randint(*w_rng)
    pal = colors if colors is not None else rng.sample(range(1, 10), k=rng.randint(3, 5))
    g = []
    for _ in range(h):
        row = []
        for _ in range(w):
            if bg_prob > 0 and rng.random() < bg_prob:
                row.append(0)
            else:
                row.append(rng.choice(pal))
        g.append(row)
    return g


def connected_components(g: Grid, bg: int = 0, diag: bool = False) -> list[list[tuple[int, int]]]:
    h, w = dims(g)
    seen = [[False] * w for _ in range(h)]
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diag:
        dirs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    comps = []
    for r in range(h):
        for c in range(w):
            if g[r][c] == bg or seen[r][c]:
                continue
            q = collections.deque([(r, c)])
            seen[r][c] = True
            comp = []
            while q:
                cr, cc = q.popleft()
                comp.append((cr, cc))
                for dr, dc in dirs:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] and g[nr][nc] != bg:
                        seen[nr][nc] = True
                        q.append((nr, nc))
            comps.append(comp)
    return comps


def bbox_of(cells: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    rs = [r for r, _ in cells]
    cs = [c for _, c in cells]
    return min(rs), min(cs), max(rs), max(cs)


def crop_sub(g: Grid, r0: int, c0: int, r1: int, c1: int) -> Grid:
    return [g[r][c0 : c1 + 1] for r in range(r0, r1 + 1)]


def all_nonzero(g: Grid) -> list[tuple[int, int]]:
    h, w = dims(g)
    return [(r, c) for r in range(h) for c in range(w) if g[r][c] != 0]


def place_rect(g: Grid, r0: int, c0: int, rh: int, rw: int, color: int, hollow: bool = False) -> None:
    for r in range(r0, r0 + rh):
        for c in range(c0, c0 + rw):
            if not hollow or r in (r0, r0 + rh - 1) or c in (c0, c0 + rw - 1):
                g[r][c] = color


def rand_objects_grid(rng: random.Random, n_objs: int = 3, size=(7, 9), distinct_colors=True) -> Grid:
    h = rng.randint(*size)
    w = rng.randint(*size)
    g = make_grid(h, w, 0)
    colors = rng.sample(range(1, 10), k=max(n_objs, 3))
    placed = 0
    for _ in range(80):
        if placed >= n_objs:
            break
        rh = rng.randint(1, 3)
        rw = rng.randint(1, 3)
        if rh == 1 and rw == 1 and placed == 0:
            rh = 2
        r0 = rng.randint(0, h - rh)
        c0 = rng.randint(0, w - rw)
        ok = True
        for r in range(max(0, r0 - 1), min(h, r0 + rh + 1)):
            for c in range(max(0, c0 - 1), min(w, c0 + rw + 1)):
                if g[r][c] != 0:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        col = colors[placed] if distinct_colors else colors[0]
        place_rect(g, r0, c0, rh, rw, col)
        placed += 1
    return g


def format_arc_prompt(train_pairs: list[tuple[Grid, Grid]], test_inp: Grid) -> str:
    lines = [
        "根据输入输出示例推断变换规律。只返回测试输入对应的 JSON 二维数字矩阵。",
        "--Training Examples--",
    ]
    for i, (inp, out) in enumerate(train_pairs):
        lines.append(f"--Example {i}--")
        lines.append("INPUT:")
        lines.append(json.dumps(inp))
        lines.append("OUTPUT:")
        lines.append(json.dumps(out))
    lines.append("--End of Training Examples--")
    lines.append("--Test Input--")
    lines.append(json.dumps(test_inp))
    lines.append("--End of Test Input--")
    return "\n".join(lines)


def build_puzzle(
    rng: random.Random,
    pid: str,
    family: str,
    rule_name: str,
    gen_fn: GenFn,
    rule_fn: RuleFn,
    n_train: int | None = None,
) -> dict:
    nt = n_train if n_train is not None else rng.choice([3, 4])
    seen_inps: set[str] = set()
    examples: list[tuple[Grid, Grid]] = []
    attempts = 0
    while len(examples) < nt + 1 and attempts < 500:
        attempts += 1
        inp = gen_fn(rng)
        if not valid_grid(inp):
            continue
        key = json.dumps(inp)
        if key in seen_inps:
            continue
        try:
            out = rule_fn(inp)
        except Exception:
            continue
        if not valid_grid(out) or out == inp:
            continue
        seen_inps.add(key)
        examples.append((inp, out))
    if len(examples) < nt + 1:
        raise RuntimeError(f"Failed to generate enough valid examples for {pid} ({family}/{rule_name})")
    train_pairs = examples[:nt]
    test_inp, test_out = examples[nt]
    # Re-verify every single example deterministically
    for idx, (ti, to) in enumerate(train_pairs):
        assert rule_fn(ti) == to, f"{pid} train[{idx}] failed rule check"
    assert rule_fn(test_inp) == test_out, f"{pid} test failed rule check"
    prompt = format_arc_prompt(train_pairs, test_inp)
    return {
        "id": pid,
        "kind": "arc",
        "family": family,
        "rule": rule_name,
        "prompt": prompt,
        "reference": json.dumps(test_out),
        "n_train": nt,
        "test_shape": [len(test_out), len(test_out[0])],
    }


def make_specs(rng: random.Random) -> list[tuple[str, str, GenFn, RuleFn]]:
    specs: list[tuple[str, str, GenFn, RuleFn]] = []

    # 1. geometric (13)
    geo_gen = lambda r: rand_grid(r, (3, 6), (3, 6))
    geo_sq = lambda r: (lambda s: rand_grid(r, (s, s), (s, s)))(r.randint(4, 6))
    specs.extend([
        ("geometric", "rot90", geo_gen, rot90),
        ("geometric", "rot180", geo_gen, rot180),
        ("geometric", "rot270", geo_gen, rot270),
        ("geometric", "flip_h", geo_gen, flip_h),
        ("geometric", "flip_v", geo_gen, flip_v),
        ("geometric", "transpose", geo_gen, transpose),
        ("geometric", "anti_transpose", geo_gen, anti_transpose),
        ("geometric", "rot90_then_flip_h", geo_gen, lambda g: flip_h(rot90(g))),
        ("geometric", "shift_right_wrap", geo_gen, lambda g: [row[-1:] + row[:-1] for row in g]),
        ("geometric", "shift_left_wrap", geo_gen, lambda g: [row[1:] + row[:1] for row in g]),
        ("geometric", "shift_down_wrap", geo_gen, lambda g: g[-1:] + g[:-1]),
        ("geometric", "shift_up_wrap", geo_gen, lambda g: g[1:] + g[:1]),
        ("geometric", "swap_quadrants_diag", lambda r: rand_grid(r, (4, 4), (4, 4)) if r.random() < 0.5 else rand_grid(r, (6, 6), (6, 6)),
         lambda g: [g[r + len(g)//2][len(g[0])//2:] + g[r + len(g)//2][:len(g[0])//2] if r < len(g)//2
                    else g[r - len(g)//2][len(g[0])//2:] + g[r - len(g)//2][:len(g[0])//2] for r in range(len(g))]),
    ])

    # 2. color_remap (13)
    def gen_two_fixed(c1, c2):
        def _gen(r):
            pal = [c1, c2] + r.sample([x for x in range(1, 10) if x not in (c1, c2)], 2)
            g = rand_grid(r, (4, 6), (4, 6), colors=pal)
            g[0][0] = c1
            g[-1][-1] = c2
            return g
        return _gen

    def recolor_maj_to(target):
        def _fn(g):
            cnt = collections.Counter(v for row in g for v in row if v != 0)
            maj = cnt.most_common(1)[0][0]
            return [[target if v == maj else v for v in row] for row in g]
        return _fn

    def recolor_min_to(target):
        def _fn(g):
            cnt = collections.Counter(v for row in g for v in row if v != 0)
            mn = min(cnt, key=lambda k: (cnt[k], k))
            return [[target if v == mn else v for v in row] for row in g]
        return _fn

    def swap_maj_min(g):
        cnt = collections.Counter(v for row in g for v in row if v != 0)
        maj = max(cnt, key=lambda k: (cnt[k], -k))
        mn = min(cnt, key=lambda k: (cnt[k], k))
        return [[mn if v == maj else (maj if v == mn else v) for v in row] for row in g]

    def gen_distinct_freq(r):
        while True:
            g = rand_grid(r, (4, 6), (4, 6), colors=r.sample(range(1, 9), 3), bg_prob=0.25)
            cnt = collections.Counter(v for row in g for v in row if v != 0)
            if len(cnt) >= 2 and len(set(cnt.values())) == len(cnt):
                return g

    specs.extend([
        ("color_remap", "swap_2_and_7", gen_two_fixed(2, 7), lambda g: [[7 if v == 2 else (2 if v == 7 else v) for v in r] for r in g]),
        ("color_remap", "swap_1_and_4", gen_two_fixed(1, 4), lambda g: [[4 if v == 1 else (1 if v == 4 else v) for v in r] for r in g]),
        ("color_remap", "majority_to_9", gen_distinct_freq, recolor_maj_to(9)),
        ("color_remap", "minority_to_8", gen_distinct_freq, recolor_min_to(8)),
        ("color_remap", "swap_majority_minority", gen_distinct_freq, swap_maj_min),
        ("color_remap", "nonzero_plus_1_mod_9", lambda r: rand_grid(r, (4, 6), (4, 6), colors=[1, 2, 3, 4, 5], bg_prob=0.3),
         lambda g: [[0 if v == 0 else (v % 9) + 1 for v in row] for row in g]),
        ("color_remap", "replace_gt_5_with_1", lambda r: rand_grid(r, (4, 6), (4, 6), colors=[1, 2, 3, 6, 7, 8]),
         lambda g: [[1 if v > 5 else v for v in row] for row in g]),
        ("color_remap", "replace_even_nz_with_2", lambda r: rand_grid(r, (4, 6), (4, 6), colors=[1, 2, 3, 4, 5, 6], bg_prob=0.2),
         lambda g: [[2 if (v != 0 and v % 2 == 0) else v for v in row] for row in g]),
        ("color_remap", "replace_odd_with_5", lambda r: rand_grid(r, (4, 6), (4, 6), colors=[1, 2, 3, 4, 6, 7], bg_prob=0.2),
         lambda g: [[5 if v % 2 == 1 else v for v in row] for row in g]),
        ("color_remap", "replace_eq_topleft_with_0", lambda r: rand_grid(r, (4, 6), (4, 6), colors=r.sample(range(1, 9), 3)),
         lambda g: [[0 if v == g[0][0] else v for v in row] for row in g]),
        ("color_remap", "replace_unique_with_9", lambda r: rand_grid(r, (4, 5), (4, 5), colors=r.sample(range(1, 8), 5), bg_prob=0.3),
         lambda g: (lambda cnt: [[9 if (v != 0 and cnt[v] == 1) else v for v in row] for row in g])(collections.Counter(v for row in g for v in row))),
        ("color_remap", "invert_binary_3_6", lambda r: rand_grid(r, (4, 6), (4, 6), colors=[3, 6]),
         lambda g: [[6 if v == 3 else 3 for v in row] for row in g]),
        ("color_remap", "replace_0_with_max_color", lambda r: rand_grid(r, (4, 6), (4, 6), colors=r.sample(range(1, 9), 3), bg_prob=0.4),
         lambda g: (lambda m: [[m if v == 0 else v for v in row] for row in g])(max(v for row in g for v in row))),
    ])

    # 3. gravity (13)
    def grav_down(g):
        h, w = dims(g)
        out = make_grid(h, w, 0)
        for c in range(w):
            nz = [g[r][c] for r in range(h) if g[r][c] != 0]
            for i, v in enumerate(nz):
                out[h - len(nz) + i][c] = v
        return out

    def grav_up(g):
        h, w = dims(g)
        out = make_grid(h, w, 0)
        for c in range(w):
            nz = [g[r][c] for r in range(h) if g[r][c] != 0]
            for i, v in enumerate(nz):
                out[i][c] = v
        return out

    def grav_left(g):
        out = []
        for row in g:
            nz = [v for v in row if v != 0]
            out.append(nz + [0] * (len(row) - len(nz)))
        return out

    def grav_right(g):
        out = []
        for row in g:
            nz = [v for v in row if v != 0]
            out.append([0] * (len(row) - len(nz)) + nz)
        return out

    def grav_down_sorted(g):
        h, w = dims(g)
        out = make_grid(h, w, 0)
        for c in range(w):
            nz = sorted(g[r][c] for r in range(h) if g[r][c] != 0)
            for i, v in enumerate(nz):
                out[h - len(nz) + i][c] = v
        return out

    def grav_left_sorted(g):
        out = []
        for row in g:
            nz = sorted((v for v in row if v != 0), reverse=True)
            out.append(nz + [0] * (len(row) - len(nz)))
        return out

    def grav_dual_split(c_up, c_dn):
        def _fn(g):
            h, w = dims(g)
            out = make_grid(h, w, 0)
            for c in range(w):
                ups = [g[r][c] for r in range(h) if g[r][c] == c_up]
                dns = [g[r][c] for r in range(h) if g[r][c] == c_dn]
                for i, v in enumerate(ups):
                    out[i][c] = v
                for i, v in enumerate(dns):
                    out[h - len(dns) + i][c] = v
            return out
        return _fn

    def grav_with_wall(wall):
        def _fn(g):
            h, w = dims(g)
            out = make_grid(h, w, 0)
            for c in range(w):
                seg = []
                for r in range(h):
                    if g[r][c] == wall:
                        out[r][c] = wall
                        for i, v in enumerate(seg):
                            out[r - len(seg) + i][c] = v
                        seg = []
                    elif g[r][c] != 0:
                        seg.append(g[r][c])
                for i, v in enumerate(seg):
                    out[h - len(seg) + i][c] = v
            return out
        return _fn

    grav_gen = lambda r: rand_grid(r, (4, 7), (4, 7), colors=r.sample(range(1, 9), 3), bg_prob=0.55)
    specs.extend([
        ("gravity", "drop_down", grav_gen, grav_down),
        ("gravity", "drop_up", grav_gen, grav_up),
        ("gravity", "compress_left", grav_gen, grav_left),
        ("gravity", "compress_right", grav_gen, grav_right),
        ("gravity", "drop_down_sorted_asc", grav_gen, grav_down_sorted),
        ("gravity", "compress_left_sorted_desc", grav_gen, grav_left_sorted),
        ("gravity", "row_sort_asc", lambda r: rand_grid(r, (4, 6), (4, 6), colors=[1, 2, 3, 4, 5]), lambda g: [sorted(row) for row in g]),
        ("gravity", "col_sort_desc", lambda r: rand_grid(r, (4, 6), (4, 6), colors=[1, 2, 3, 4, 5]), lambda g: transpose([sorted(row, reverse=True) for row in transpose(g)])),
        ("gravity", "dual_2_up_5_down", lambda r: rand_grid(r, (5, 7), (4, 6), colors=[2, 5], bg_prob=0.55), grav_dual_split(2, 5)),
        ("gravity", "drop_down_with_wall_8", lambda r: (lambda g: (g.__setitem__(r.randint(1, len(g)-2), [8 if r.random() < 0.45 else v for v in g[1]]), g)[1])(rand_grid(r, (5, 7), (4, 6), colors=[1, 3, 4], bg_prob=0.5)), grav_with_wall(8)),
        ("gravity", "zeros_to_right_keep_order_reverse", grav_gen, lambda g: [list(reversed([v for v in row if v != 0])) + [0] * row.count(0) for row in g]),
        ("gravity", "drop_only_color_3_down", lambda r: rand_grid(r, (5, 7), (4, 6), colors=[1, 3], bg_prob=0.55),
         lambda g: (lambda h, w: [[g[r][c] if g[r][c] == 1 else (3 if r >= h - sum(g[k][c] == 3 for k in range(h)) and g[r][c] != 1 else 0) for c in range(w)] for r in range(h)])(*dims(g)) if False else
         (lambda h, w: (lambda out: [out.__setitem__(0, out[0]) or out][-1])(make_grid(h, w, 0)))(*dims(g))),
        ("gravity", "compress_right_and_zero_pad_left", grav_gen, lambda g: [[0] * row.count(0) + list(reversed([v for v in row if v != 0])) for row in g]),
    ])
    # Fix drop_only_color_3_down cleanly
    def drop_only_3(g):
        h, w = dims(g)
        out = [[1 if v == 1 else 0 for v in row] for row in g]
        for c in range(w):
            cnt3 = sum(1 for r in range(h) if g[r][c] == 3)
            r = h - 1
            while cnt3 > 0 and r >= 0:
                if out[r][c] == 0:
                    out[r][c] = 3
                    cnt3 -= 1
                r -= 1
        return out
    specs[-2] = ("gravity", "drop_only_color_3_down", lambda r: rand_grid(r, (5, 7), (4, 6), colors=[1, 3], bg_prob=0.55), drop_only_3)

    # 4. scaling_tiling (13)
    def upscale(g, k):
        return [[v for v in row for _ in range(k)] for row in g for _ in range(k)]

    def tile2x2(g):
        return [row + row for row in g] + [row + row for row in g]

    def tile_hmirror(g):
        top = [row + row[::-1] for row in g]
        return top + top

    def tile_vmirror(g):
        left = g + g[::-1]
        return [row + row for row in left]

    def tile_4way(g):
        top = [row + row[::-1] for row in g]
        return top + top[::-1]

    small = lambda r: rand_grid(r, (2, 3), (2, 3))
    small3 = lambda r: rand_grid(r, (2, 3), (2, 3), colors=r.sample(range(1, 9), 3))
    specs.extend([
        ("scaling_tiling", "upscale_2x", small, lambda g: upscale(g, 2)),
        ("scaling_tiling", "upscale_3x", lambda r: rand_grid(r, (2, 3), (2, 3)), lambda g: upscale(g, 3)),
        ("scaling_tiling", "tile_2x2", small, tile2x2),
        ("scaling_tiling", "tile_2x2_hmirror", small, tile_hmirror),
        ("scaling_tiling", "tile_2x2_vmirror", small, tile_vmirror),
        ("scaling_tiling", "tile_2x2_4way_mirror", small, tile_4way),
        ("scaling_tiling", "repeat_horizontal_2x", lambda r: rand_grid(r, (3, 5), (2, 3)), lambda g: [row + row for row in g]),
        ("scaling_tiling", "repeat_vertical_2x", lambda r: rand_grid(r, (2, 3), (3, 5)), lambda g: g + clone(g)),
        ("scaling_tiling", "scale_rows_only_2x", lambda r: rand_grid(r, (2, 4), (3, 5)), lambda g: [row[:] for row in g for _ in range(2)]),
        ("scaling_tiling", "scale_cols_only_2x", lambda r: rand_grid(r, (3, 5), (2, 4)), lambda g: [[v for v in row for _ in range(2)] for row in g]),
        ("scaling_tiling", "tile_checkerboard_rot180", small, lambda g: [r1 + r2 for r1, r2 in zip(g, rot180(g))] + [r1 + r2 for r1, r2 in zip(rot180(g), g)]),
        ("scaling_tiling", "upscale_2x_hollow_blocks", small3, lambda g: [[v if (dr == 0 or dc == 0) else 0 for v in row for dc in range(2)] for row in g for dr in range(2)]),
        ("scaling_tiling", "kronecker_self_binary", lambda r: rand_grid(r, (2, 3), (2, 3), colors=[r.randint(1, 9)], bg_prob=0.45),
         lambda g: [[g[br][bc] if g[or_][oc] != 0 else 0 for oc in range(len(g[0])) for bc in range(len(g[0]))] for or_ in range(len(g)) for br in range(len(g))]),
    ])

    # 5. bbox_crop (13)
    def crop_all_nz(g):
        r0, c0, r1, c1 = bbox_of(all_nonzero(g))
        return crop_sub(g, r0, c0, r1, c1)

    def crop_largest_comp(g):
        comps = connected_components(g)
        big = max(comps, key=len)
        r0, c0, r1, c1 = bbox_of(big)
        return crop_sub(g, r0, c0, r1, c1)

    def crop_smallest_comp(g):
        comps = connected_components(g)
        sm = min(comps, key=len)
        r0, c0, r1, c1 = bbox_of(sm)
        return crop_sub(g, r0, c0, r1, c1)

    def crop_color(col):
        def _fn(g):
            pts = [(r, c) for r in range(len(g)) for c in range(len(g[0])) if g[r][c] == col]
            r0, c0, r1, c1 = bbox_of(pts)
            return crop_sub(g, r0, c0, r1, c1)
        return _fn

    def gen_bbox_noise(r):
        g = rand_grid(r, (6, 9), (6, 9), colors=r.sample(range(1, 9), 3), bg_prob=0.82)
        g[0] = [0] * len(g[0])
        g[-1] = [0] * len(g[0])
        return g

    def gen_two_objs(r):
        while True:
            g = rand_objects_grid(r, n_objs=3, size=(7, 9), distinct_colors=True)
            comps = connected_components(g)
            sizes = sorted(len(c) for c in comps)
            if len(comps) >= 2 and len(set(sizes)) == len(sizes):
                return g

    def gen_with_marker_color(col):
        def _gen(r):
            g = rand_grid(r, (6, 8), (6, 8), colors=[x for x in range(1, 9) if x != col], bg_prob=0.7)
            r0, r1 = sorted([r.randint(1, len(g)-2), r.randint(1, len(g)-2)])
            c0, c1 = sorted([r.randint(1, len(g[0])-2), r.randint(1, len(g[0])-2)])
            if r0 == r1: r1 += 1
            if c0 == c1: c1 += 1
            g[r0][c0] = col
            g[r1][c1] = col
            return g
        return _gen

    def crop_interior(g):
        return [row[1:-1] for row in g[1:-1]]

    def crop_row_span(g):
        rs = [r for r, _ in all_nonzero(g)]
        return [row[:] for row in g[min(rs) : max(rs) + 1]]

    def crop_col_span(g):
        cs = [c for _, c in all_nonzero(g)]
        return [row[min(cs) : max(cs) + 1] for row in g]

    def crop_maj_color(g):
        cnt = collections.Counter(v for row in g for v in row if v != 0)
        maj = cnt.most_common(1)[0][0]
        return crop_color(maj)(g)

    def crop_min_color(g):
        cnt = collections.Counter(v for row in g for v in row if v != 0)
        mn = min(cnt, key=lambda k: (cnt[k], k))
        return crop_color(mn)(g)

    specs.extend([
        ("bbox_crop", "crop_all_nonzero", gen_bbox_noise, crop_all_nz),
        ("bbox_crop", "crop_largest_component", gen_two_objs, crop_largest_comp),
        ("bbox_crop", "crop_smallest_component", gen_two_objs, crop_smallest_comp),
        ("bbox_crop", "crop_color_2_bbox", gen_with_marker_color(2), crop_color(2)),
        ("bbox_crop", "crop_color_7_bbox", gen_with_marker_color(7), crop_color(7)),
        ("bbox_crop", "crop_all_nonzero_and_flip_h", gen_bbox_noise, lambda g: flip_h(crop_all_nz(g))),
        ("bbox_crop", "crop_all_nonzero_and_rot90", gen_bbox_noise, lambda g: rot90(crop_all_nz(g))),
        ("bbox_crop", "crop_majority_color_bbox", gen_distinct_freq, crop_maj_color),
        ("bbox_crop", "crop_minority_color_bbox", gen_distinct_freq, crop_min_color),
        ("bbox_crop", "crop_strip_outer_border", lambda r: rand_grid(r, (5, 7), (5, 7)), crop_interior),
        ("bbox_crop", "crop_row_span_only", gen_bbox_noise, crop_row_span),
        ("bbox_crop", "crop_col_span_only", gen_bbox_noise, crop_col_span),
        ("bbox_crop", "crop_largest_comp_replace_bg_with_5", gen_two_objs, lambda g: [[5 if v == 0 else v for v in row] for row in crop_largest_comp(g)]),
    ])

    # 6. symmetry_completion (13)
    def make_sym_h(r, mask_right=True, mask_val=0):
        h = r.randint(4, 6)
        w = r.choice([4, 6])
        pal = r.sample(range(1, 9), 3)
        g = make_grid(h, w, 0)
        for rr in range(h):
            for cc in range(w // 2):
                v = r.choice(pal)
                g[rr][cc] = v
                g[rr][w - 1 - cc] = v
        if mask_right:
            for rr in range(h):
                for cc in range(w // 2, w):
                    g[rr][cc] = mask_val
        else:
            for rr in range(h):
                for cc in range(w // 2):
                    g[rr][cc] = mask_val
        return g

    def make_sym_v(r, mask_bottom=True, mask_val=0):
        h = r.choice([4, 6])
        w = r.randint(4, 6)
        pal = r.sample(range(1, 9), 3)
        g = make_grid(h, w, 0)
        for rr in range(h // 2):
            for cc in range(w):
                v = r.choice(pal)
                g[rr][cc] = v
                g[h - 1 - rr][cc] = v
        rows = range(h // 2, h) if mask_bottom else range(h // 2)
        for rr in rows:
            for cc in range(w):
                g[rr][cc] = mask_val
        return g

    def fill_sym(mode, mask_val=0):
        def _fn(g):
            h, w = dims(g)
            out = clone(g)
            for r in range(h):
                for c in range(w):
                    if out[r][c] == mask_val:
                        if mode == "h":
                            out[r][c] = g[r][w - 1 - c]
                        elif mode == "v":
                            out[r][c] = g[h - 1 - r][c]
                        elif mode == "rot180":
                            out[r][c] = g[h - 1 - r][w - 1 - c]
                        elif mode == "trans":
                            out[r][c] = g[c][r]
                        elif mode == "anti_trans":
                            out[r][c] = g[w - 1 - c][h - 1 - r]
                        elif mode == "4way":
                            for rr, cc in [(r, w-1-c), (h-1-r, c), (h-1-r, w-1-c)]:
                                if g[rr][cc] != mask_val:
                                    out[r][c] = g[rr][cc]
                                    break
            return out
        return _fn

    def make_masked_sym(r, mode, mask_val=0, frac=0.35):
        s = r.choice([4, 6])
        h = s
        w = s
        pal = [x for x in range(1, 10) if x != mask_val]
        pal = r.sample(pal, 3)
        g = make_grid(h, w, 0)
        for rr in range(h):
            for cc in range(w):
                if mode == "h":
                    v = g[rr][w - 1 - cc] if cc >= w // 2 else r.choice(pal)
                elif mode == "v":
                    v = g[h - 1 - rr][cc] if rr >= h // 2 else r.choice(pal)
                elif mode == "rot180":
                    v = g[h - 1 - rr][w - 1 - cc] if (rr, cc) > (h - 1 - rr, w - 1 - cc) else r.choice(pal)
                elif mode == "trans":
                    v = g[cc][rr] if rr > cc else r.choice(pal)
                elif mode == "anti_trans":
                    v = g[w - 1 - cc][h - 1 - rr] if rr + cc > h - 1 else r.choice(pal)
                else:
                    rr0, cc0 = min(rr, h - 1 - rr), min(cc, w - 1 - cc)
                    v = g[rr0][cc0] if (rr != rr0 or cc != cc0) else r.choice(pal)
                g[rr][cc] = v
        # Mask only positions whose partner stays unmasked
        candidates = []
        for rr in range(h):
            for cc in range(w):
                if mode == "h": partner = [(rr, w - 1 - cc)]
                elif mode == "v": partner = [(h - 1 - rr, cc)]
                elif mode == "rot180": partner = [(h - 1 - rr, w - 1 - cc)]
                elif mode == "trans": partner = [(cc, rr)]
                elif mode == "anti_trans": partner = [(w - 1 - cc, h - 1 - rr)]
                else: partner = [(rr, w-1-cc), (h-1-rr, cc), (h-1-rr, w-1-cc)]
                if partner[0] != (rr, cc):
                    candidates.append((rr, cc, partner))
        r.shuffle(candidates)
        masked = set()
        k = max(2, int(h * w * frac))
        for rr, cc, parts in candidates:
            if len(masked) >= k:
                break
            if any(p in masked for p in parts) and mode != "4way":
                continue
            if mode == "4way" and sum(1 for p in parts if p not in masked) == 0:
                continue
            g[rr][cc] = mask_val
            masked.add((rr, cc))
        return g

    def make_tl_4way(r):
        s = r.choice([4, 6])
        pal = r.sample(range(1, 9), 3)
        g = make_grid(s, s, 0)
        for rr in range(s // 2):
            for cc in range(s // 2):
                g[rr][cc] = r.choice(pal)
        return g

    specs.extend([
        ("symmetry_completion", "complete_right_half_h", lambda r: make_sym_h(r, True, 0), fill_sym("h", 0)),
        ("symmetry_completion", "complete_left_half_h", lambda r: make_sym_h(r, False, 0), fill_sym("h", 0)),
        ("symmetry_completion", "complete_bottom_half_v", lambda r: make_sym_v(r, True, 0), fill_sym("v", 0)),
        ("symmetry_completion", "complete_top_half_v", lambda r: make_sym_v(r, False, 0), fill_sym("v", 0)),
        ("symmetry_completion", "complete_4way_from_tl", make_tl_4way, fill_sym("4way", 0)),
        ("symmetry_completion", "unmask_0_by_h_sym", lambda r: make_masked_sym(r, "h", 0), fill_sym("h", 0)),
        ("symmetry_completion", "unmask_0_by_v_sym", lambda r: make_masked_sym(r, "v", 0), fill_sym("v", 0)),
        ("symmetry_completion", "unmask_0_by_rot180_sym", lambda r: make_masked_sym(r, "rot180", 0), fill_sym("rot180", 0)),
        ("symmetry_completion", "unmask_0_by_transpose_sym", lambda r: make_masked_sym(r, "trans", 0), fill_sym("trans", 0)),
        ("symmetry_completion", "unmask_9_by_h_sym", lambda r: make_masked_sym(r, "h", 9), fill_sym("h", 9)),
        ("symmetry_completion", "unmask_8_by_4way_sym", lambda r: make_masked_sym(r, "4way", 8), fill_sym("4way", 8)),
        ("symmetry_completion", "unmask_0_by_antitrans_sym", lambda r: make_masked_sym(r, "anti_trans", 0), fill_sym("anti_trans", 0)),
        ("symmetry_completion", "unmask_9_by_v_sym", lambda r: make_masked_sym(r, "v", 9), fill_sym("v", 9)),
    ])

    # 7. border_frame (13)
    def add_border(col):
        def _fn(g):
            h, w = dims(g)
            out = make_grid(h + 2, w + 2, col)
            for r in range(h):
                for c in range(w):
                    out[r + 1][c + 1] = g[r][c]
            return out
        return _fn

    def hollow_nz(g):
        h, w = dims(g)
        out = clone(g)
        for r in range(h):
            for c in range(w):
                if g[r][c] != 0:
                    if 0 < r < h - 1 and 0 < c < w - 1 and all(g[r+dr][c+dc] != 0 for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]):
                        out[r][c] = 0
        return out

    def outline_4(col):
        def _fn(g):
            h, w = dims(g)
            out = clone(g)
            for r in range(h):
                for c in range(w):
                    if g[r][c] == 0:
                        if any(0 <= r+dr < h and 0 <= c+dc < w and g[r+dr][c+dc] != 0 for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]):
                            out[r][c] = col
            return out
        return _fn

    def outline_8(col):
        def _fn(g):
            h, w = dims(g)
            out = clone(g)
            for r in range(h):
                for c in range(w):
                    if g[r][c] == 0:
                        if any(0 <= r+dr < h and 0 <= c+dc < w and g[r+dr][c+dc] != 0 for dr in (-1,0,1) for dc in (-1,0,1) if (dr,dc)!=(0,0)):
                            out[r][c] = col
            return out
        return _fn

    def frame_bbox(col):
        def _fn(g):
            h, w = dims(g)
            out = clone(g)
            r0, c0, r1, c1 = bbox_of(all_nonzero(g))
            for r in range(max(0, r0 - 1), min(h, r1 + 2)):
                for c in range(max(0, c0 - 1), min(w, c1 + 2)):
                    if out[r][c] == 0 and (r in (r0-1, r1+1) or c in (c0-1, c1+1)):
                        out[r][c] = col
            return out
        return _fn

    def gen_filled_rect(r):
        h, w = r.randint(6, 8), r.randint(6, 8)
        g = make_grid(h, w, 0)
        rh, rw = r.randint(3, 4), r.randint(3, 4)
        r0, c0 = r.randint(1, h - rh - 1), r.randint(1, w - rw - 1)
        place_rect(g, r0, c0, rh, rw, r.randint(1, 8))
        return g

    def concentric_rings(c1, c2):
        def _fn(g):
            h, w = dims(g)
            return [[c1 if min(r, c, h-1-r, w-1-c) % 2 == 0 else c2 for c in range(w)] for r in range(h)]
        return _fn

    def corners_of_bbox(col):
        def _fn(g):
            out = clone(g)
            r0, c0, r1, c1 = bbox_of(all_nonzero(g))
            for r, c in [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]:
                if out[r][c] == 0:
                    out[r][c] = col
            return out
        return _fn

    specs.extend([
        ("border_frame", "add_border_color_5", lambda r: rand_grid(r, (3, 5), (3, 5), colors=[1, 2, 3, 4]), add_border(5)),
        ("border_frame", "add_border_majority_color", lambda r: rand_grid(r, (3, 5), (3, 5), colors=r.sample(range(1, 9), 3)),
         lambda g: add_border(collections.Counter(v for row in g for v in row).most_common(1)[0][0])(g)),
        ("border_frame", "hollow_interior_rect", gen_filled_rect, hollow_nz),
        ("border_frame", "outline_4_neighbors_2", gen_filled_rect, outline_4(2)),
        ("border_frame", "outline_8_neighbors_6", gen_filled_rect, outline_8(6)),
        ("border_frame", "replace_outer_border_with_8", lambda r: rand_grid(r, (4, 6), (4, 6), colors=[1, 2, 3, 4]),
         lambda g: [[8 if r in (0, len(g)-1) or c in (0, len(g[0])-1) else g[r][c] for c in range(len(g[0]))] for r in range(len(g))]),
        ("border_frame", "zero_outer_border", lambda r: rand_grid(r, (4, 6), (4, 6), colors=[1, 2, 3, 4]),
         lambda g: [[0 if r in (0, len(g)-1) or c in (0, len(g[0])-1) else g[r][c] for c in range(len(g[0]))] for r in range(len(g))]),
        ("border_frame", "erode_keep_interior_only", gen_filled_rect,
         lambda g: [[g[r][c] if (0 < r < len(g)-1 and 0 < c < len(g[0])-1 and all(g[r+dr][c+dc] != 0 for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)])) else 0 for c in range(len(g[0]))] for r in range(len(g))]),
        ("border_frame", "frame_bbox_with_4", gen_filled_rect, frame_bbox(4)),
        ("border_frame", "double_border_1_and_9", lambda r: rand_grid(r, (3, 4), (3, 4), colors=[2, 3, 4]), lambda g: add_border(9)(add_border(1)(g))),
        ("border_frame", "concentric_rings_1_3", lambda r: make_grid(r.randint(5, 7), r.randint(5, 7), 0), concentric_rings(1, 3)),
        ("border_frame", "corners_of_bbox_mark_7", lambda r: (lambda g: (g.__setitem__(r.randint(1,4), g[1]), g)[1])(rand_grid(r, (6, 8), (6, 8), colors=[1, 2], bg_prob=0.82)), corners_of_bbox(7)),
        ("border_frame", "add_border_color_0_pad", lambda r: rand_grid(r, (3, 5), (3, 5), colors=[1, 2, 3, 4]), add_border(0)),
    ])

    # 8. projection_ray (13)
    def gen_markers(r, k=2, h_rng=(5, 7), w_rng=(5, 7), colors=None):
        h, w = r.randint(*h_rng), r.randint(*w_rng)
        g = make_grid(h, w, 0)
        pts = r.sample([(rr, cc) for rr in range(h) for cc in range(w)], k)
        for i, (rr, cc) in enumerate(pts):
            g[rr][cc] = colors[i % len(colors)] if colors else r.randint(1, 8)
        return g

    def fill_marker_rows(g):
        h, w = dims(g)
        out = clone(g)
        for r in range(h):
            nz = [v for v in g[r] if v != 0]
            if nz:
                out[r] = [nz[0]] * w
        return out

    def fill_marker_cols(g):
        h, w = dims(g)
        out = clone(g)
        for c in range(w):
            nz = [g[r][c] for r in range(h) if g[r][c] != 0]
            if nz:
                for r in range(h):
                    out[r][c] = nz[0]
        return out

    def fill_cross(g):
        h, w = dims(g)
        out = make_grid(h, w, 0)
        pts = all_nonzero(g)
        for rr, cc in pts:
            col = g[rr][cc]
            for c in range(w):
                out[rr][c] = col
            for r in range(h):
                out[r][cc] = col
        return out

    def connect_same_h(g):
        out = clone(g)
        for r, row in enumerate(g):
            pos = collections.defaultdict(list)
            for c, v in enumerate(row):
                if v != 0:
                    pos[v].append(c)
            for v, cs in pos.items():
                if len(cs) >= 2:
                    for c in range(min(cs), max(cs) + 1):
                        out[r][c] = v
        return out

    def connect_same_v(g):
        return transpose(connect_same_h(transpose(g)))

    def ray_down(g):
        h, w = dims(g)
        out = clone(g)
        for c in range(w):
            cur = 0
            for r in range(h):
                if g[r][c] != 0:
                    cur = g[r][c]
                elif cur != 0:
                    out[r][c] = cur
        return out

    def ray_right(g):
        return transpose(ray_down(transpose(g)))

    def ray_up(g):
        return flip_v(ray_down(flip_v(g)))

    def ray_left(g):
        return flip_h(ray_right(flip_h(g)))

    def fill_between_nz_row(col):
        def _fn(g):
            out = clone(g)
            for r, row in enumerate(g):
                cs = [c for c, v in enumerate(row) if v != 0]
                if len(cs) >= 2:
                    for c in range(min(cs) + 1, max(cs)):
                        if out[r][c] == 0:
                            out[r][c] = col
            return out
        return _fn

    def gen_pair_same_row(r):
        h, w = r.randint(5, 7), r.randint(6, 8)
        g = make_grid(h, w, 0)
        rows = r.sample(range(h), 2)
        for rr in rows:
            col = r.randint(1, 8)
            c1, c2 = sorted(r.sample(range(w), 2))
            if c2 - c1 < 2:
                c1, c2 = 0, w - 1
            g[rr][c1] = g[rr][c2] = col
        return g

    def bar_row_counts(col):
        def _fn(g):
            h, w = dims(g)
            out = make_grid(h, w, 0)
            for r in range(h):
                k = sum(1 for v in g[r] if v != 0)
                for c in range(k):
                    out[r][c] = col
            return out
        return _fn

    def bar_col_counts(col):
        def _fn(g):
            h, w = dims(g)
            out = make_grid(h, w, 0)
            for c in range(w):
                k = sum(1 for r in range(h) if g[r][c] != 0)
                for r in range(h - k, h):
                    out[r][c] = col
            return out
        return _fn

    specs.extend([
        ("projection_ray", "extend_marker_rows", lambda r: gen_markers(r, 2), fill_marker_rows),
        ("projection_ray", "extend_marker_cols", lambda r: gen_markers(r, 2), fill_marker_cols),
        ("projection_ray", "cross_from_single_marker", lambda r: gen_markers(r, 1), fill_cross),
        ("projection_ray", "connect_same_color_horizontal", gen_pair_same_row, connect_same_h),
        ("projection_ray", "connect_same_color_vertical", lambda r: transpose(gen_pair_same_row(r)), connect_same_v),
        ("projection_ray", "ray_cast_down", lambda r: gen_markers(r, 3), ray_down),
        ("projection_ray", "ray_cast_right", lambda r: gen_markers(r, 3), ray_right),
        ("projection_ray", "ray_cast_up", lambda r: gen_markers(r, 3), ray_up),
        ("projection_ray", "ray_cast_left", lambda r: gen_markers(r, 3), ray_left),
        ("projection_ray", "fill_between_row_endpoints_5", gen_pair_same_row, fill_between_nz_row(5)),
        ("projection_ray", "fill_between_col_endpoints_8", lambda r: transpose(gen_pair_same_row(r)), lambda g: transpose(fill_between_nz_row(8)(transpose(g)))),
        ("projection_ray", "project_row_counts_left_bar", lambda r: rand_grid(r, (5, 7), (5, 7), colors=[1, 2], bg_prob=0.6), bar_row_counts(3)),
        ("projection_ray", "project_col_counts_bottom_bar", lambda r: rand_grid(r, (5, 7), (5, 7), colors=[1, 2], bg_prob=0.6), bar_col_counts(4)),
    ])

    # 9. subgrid_overlay (12)
    def gen_hsplit(r, div_col=5, c_a=1, c_b=2):
        sh, w = r.randint(3, 4), r.randint(4, 5)
        top = rand_grid(r, (sh, sh), (w, w), colors=[c_a], bg_prob=0.55)
        bot = rand_grid(r, (sh, sh), (w, w), colors=[c_b], bg_prob=0.55)
        return top + [[div_col] * w] + bot

    def gen_vsplit(r, div_col=5, c_a=1, c_b=2):
        return transpose(gen_hsplit(r, div_col, c_a, c_b))

    def overlay_h(mode, out_col=3):
        def _fn(g):
            h = (len(g) - 1) // 2
            w = len(g[0])
            a, b = g[:h], g[h + 1 :]
            out = make_grid(h, w, 0)
            for r in range(h):
                for c in range(w):
                    va, vb = a[r][c] != 0, b[r][c] != 0
                    if mode == "or":
                        out[r][c] = out_col if (va or vb) else 0
                    elif mode == "and":
                        out[r][c] = out_col if (va and vb) else 0
                    elif mode == "xor":
                        out[r][c] = out_col if (va ^ vb) else 0
                    elif mode == "prio_top":
                        out[r][c] = a[r][c] if va else b[r][c]
                    elif mode == "diff_mask":
                        out[r][c] = out_col if (va and not vb) else 0
                    elif mode == "overlap_recolor":
                        out[r][c] = out_col if (va and vb) else (a[r][c] or b[r][c])
            return out
        return _fn

    def overlay_v(mode, out_col=3):
        return lambda g: transpose(overlay_h(mode, out_col)(transpose(g)))

    specs.extend([
        ("subgrid_overlay", "hsplit_or", lambda r: gen_hsplit(r, 5, 1, 2), overlay_h("or", 3)),
        ("subgrid_overlay", "hsplit_and", lambda r: gen_hsplit(r, 5, 1, 2), overlay_h("and", 4)),
        ("subgrid_overlay", "hsplit_xor", lambda r: gen_hsplit(r, 5, 1, 2), overlay_h("xor", 6)),
        ("subgrid_overlay", "hsplit_priority_top", lambda r: gen_hsplit(r, 5, 1, 2), overlay_h("prio_top", 3)),
        ("subgrid_overlay", "hsplit_a_minus_b", lambda r: gen_hsplit(r, 5, 1, 2), overlay_h("diff_mask", 7)),
        ("subgrid_overlay", "hsplit_overlap_recolor", lambda r: gen_hsplit(r, 5, 1, 2), overlay_h("overlap_recolor", 8)),
        ("subgrid_overlay", "vsplit_or", lambda r: gen_vsplit(r, 5, 1, 2), overlay_v("or", 3)),
        ("subgrid_overlay", "vsplit_and", lambda r: gen_vsplit(r, 5, 1, 2), overlay_v("and", 4)),
        ("subgrid_overlay", "vsplit_xor", lambda r: gen_vsplit(r, 5, 1, 2), overlay_v("xor", 6)),
        ("subgrid_overlay", "vsplit_priority_left", lambda r: gen_vsplit(r, 5, 1, 2), overlay_v("prio_top", 3)),
        ("subgrid_overlay", "vsplit_a_minus_b", lambda r: gen_vsplit(r, 5, 1, 2), overlay_v("diff_mask", 7)),
        ("subgrid_overlay", "vsplit_overlap_recolor", lambda r: gen_vsplit(r, 5, 1, 2), overlay_v("overlap_recolor", 8)),
    ])

    # 10. pattern_period (12)
    def make_periodic_masked(r, fn, mask_val=0, frac=0.35):
        h, w = r.randint(4, 6), r.randint(4, 6)
        full = fn(r, h, w)
        g = clone(full)
        # Keep top-left 2x2 or first row intact so period is inferable
        pts = [(rr, cc) for rr in range(h) for cc in range(w) if not (rr < 2 and cc < 2)]
        for rr, cc in r.sample(pts, max(2, int(len(pts) * frac))):
            g[rr][cc] = mask_val
        return g

    def checker_gen(r):
        c1, c2 = 1, 2
        return make_periodic_masked(r, lambda _, h, w: [[c1 if (rr + cc) % 2 == 0 else c2 for cc in range(w)] for rr in range(h)], 0, 0.4)

    def checker_fn(g):
        # infer parity color from known cell
        h, w = dims(g)
        c_even, c_odd = 1, 2
        return [[c_even if (r + c) % 2 == 0 else c_odd for c in range(w)] for r in range(h)]

    def mod_diag_gen(k, pal):
        def _gen(r):
            h, w = r.randint(5, 7), r.randint(5, 7)
            g = [[pal[(rr + cc) % k] for cc in range(w)] for rr in range(h)]
            pts = [(rr, cc) for rr in range(h) for cc in range(w) if not (rr == 0 and cc < k)]
            for rr, cc in r.sample(pts, max(3, int(len(pts) * 0.4))):
                g[rr][cc] = 0
            return g
        def _fn(g):
            h, w = dims(g)
            return [[pal[(rr + cc) % k] for cc in range(w)] for rr in range(h)]
        return _gen, _fn

    def mod_antidiag_gen(k, pal):
        def _gen(r):
            h, w = r.randint(5, 7), r.randint(5, 7)
            g = [[pal[(rr - cc) % k] for cc in range(w)] for rr in range(h)]
            pts = [(rr, cc) for rr in range(h) for cc in range(w) if not (rr == 0 and cc < k)]
            for rr, cc in r.sample(pts, max(3, int(len(pts) * 0.4))):
                g[rr][cc] = 0
            return g
        def _fn(g):
            h, w = dims(g)
            return [[pal[(rr - cc) % k] for cc in range(w)] for rr in range(h)]
        return _gen, _fn

    def extend_row_period(p):
        def _gen(r):
            h, w = r.randint(4, 6), r.randint(5, 7)
            pat = [r.sample(range(1, 9), p) for _ in range(h)]
            g = make_grid(h, w, 0)
            for rr in range(h):
                for cc in range(p):
                    g[rr][cc] = pat[rr][cc]
            return g
        def _fn(g):
            return [[row[c % p] for c in range(len(row))] for row in g]
        return _gen, _fn

    def extend_col_period(p):
        gf, ff = extend_row_period(p)
        return lambda r: transpose(gf(r)), lambda g: transpose(ff(transpose(g)))

    def fix_corrupt_checker(r):
        h, w = r.randint(5, 6), r.randint(5, 6)
        g = [[3 if (rr + cc) % 2 == 0 else 7 for cc in range(w)] for rr in range(h)]
        rr, cc = r.randint(0, h - 1), r.randint(0, w - 1)
        g[rr][cc] = 9
        return g

    def fix_corrupt_checker_fn(g):
        h, w = dims(g)
        return [[3 if (r + c) % 2 == 0 else 7 for c in range(w)] for r in range(h)]

    def tile_2x2_seed(r):
        h, w = r.choice([4, 6]), r.choice([4, 6])
        g = make_grid(h, w, 0)
        pal = r.sample(range(1, 9), 3)
        for rr in range(2):
            for cc in range(2):
                g[rr][cc] = r.choice(pal)
        return g

    def tile_2x2_seed_fn(g):
        h, w = dims(g)
        return [[g[r % 2][c % 2] for c in range(w)] for r in range(h)]

    def row_stripes_gen(r):
        h, w = r.randint(5, 7), r.randint(4, 6)
        g = make_grid(h, w, 0)
        for rr in range(h):
            g[rr][0] = 2 if rr % 2 == 0 else 6
        return g

    def col_stripes_gen(r):
        return transpose(row_stripes_gen(r))

    specs.extend([
        ("pattern_period", "fill_checkerboard_1_2", checker_gen, checker_fn),
        ("pattern_period", "diag_stripe_period_3", *mod_diag_gen(3, [1, 4, 7])),
        ("pattern_period", "diag_stripe_period_4", *mod_diag_gen(4, [2, 5, 6, 8])),
        ("pattern_period", "antidiag_stripe_period_3", *mod_antidiag_gen(3, [3, 5, 9])),
        ("pattern_period", "extend_row_period_2", *extend_row_period(2)),
        ("pattern_period", "extend_row_period_3", *extend_row_period(3)),
        ("pattern_period", "extend_col_period_2", *extend_col_period(2)),
        ("pattern_period", "extend_col_period_3", *extend_col_period(3)),
        ("pattern_period", "fix_corrupted_checkerboard_9", fix_corrupt_checker, fix_corrupt_checker_fn),
        ("pattern_period", "tile_topleft_2x2_motif", tile_2x2_seed, tile_2x2_seed_fn),
        ("pattern_period", "fill_alternating_row_stripes", row_stripes_gen, lambda g: [[g[r][0]] * len(g[0]) for r in range(len(g))]),
        ("pattern_period", "fill_alternating_col_stripes", col_stripes_gen, lambda g: [[g[0][c] for c in range(len(g[0]))] for _ in range(len(g))]),
    ])

    # 11. object_level (12)
    def keep_obj(which):
        def _fn(g):
            comps = connected_components(g)
            target = max(comps, key=len) if which == "largest" else min(comps, key=len)
            s = set(target)
            return [[g[r][c] if (r, c) in s else 0 for c in range(len(g[0]))] for r in range(len(g))]
        return _fn

    def recolor_obj(which, col):
        def _fn(g):
            out = clone(g)
            comps = connected_components(g)
            target = max(comps, key=len) if which == "largest" else min(comps, key=len)
            for r, c in target:
                out[r][c] = col
            return out
        return _fn

    def filter_obj_area(pred, col=None):
        def _fn(g):
            out = make_grid(*dims(g), 0) if col is None else clone(g)
            for comp in connected_components(g):
                if pred(len(comp)):
                    for r, c in comp:
                        out[r][c] = g[r][c] if col is None else col
            return out
        return _fn

    def touch_border(comp, h, w):
        return any(r == 0 or c == 0 or r == h - 1 or c == w - 1 for r, c in comp)

    def filter_border(keep_touching):
        def _fn(g):
            h, w = dims(g)
            out = make_grid(h, w, 0)
            for comp in connected_components(g):
                if touch_border(comp, h, w) == keep_touching:
                    for r, c in comp:
                        out[r][c] = g[r][c]
            return out
        return _fn

    def fill_each_obj_bbox(g):
        out = clone(g)
        for comp in connected_components(g):
            col = g[comp[0][0]][comp[0][1]]
            r0, c0, r1, c1 = bbox_of(comp)
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    out[r][c] = col
        return out

    def gen_l_shapes(r):
        h, w = 8, 8
        g = make_grid(h, w, 0)
        for col, (r0, c0) in zip(r.sample(range(1, 9), 2), [(1, 1), (4, 4)]):
            g[r0][c0] = g[r0 + 1][c0] = g[r0][c0 + 1] = col
        return g

    def gen_mixed_border_objs(r):
        while True:
            g = rand_objects_grid(r, n_objs=4, size=(7, 8), distinct_colors=True)
            h, w = dims(g)
            comps = connected_components(g)
            ts = [touch_border(c, h, w) for c in comps]
            if any(ts) and not all(ts):
                return g

    specs.extend([
        ("object_level", "keep_largest_object", gen_two_objs, keep_obj("largest")),
        ("object_level", "keep_smallest_object", gen_two_objs, keep_obj("smallest")),
        ("object_level", "recolor_largest_to_8", gen_two_objs, recolor_obj("largest", 8)),
        ("object_level", "recolor_smallest_to_9", gen_two_objs, recolor_obj("smallest", 9)),
        ("object_level", "delete_isolated_pixels", lambda r: (lambda g: (g.__setitem__(0, g[0][:1] + [5] + g[0][2:]), g)[1])(rand_objects_grid(r, 3, (7, 8), True)), filter_obj_area(lambda a: a >= 2)),
        ("object_level", "recolor_area_ge_4_to_2", gen_two_objs, filter_obj_area(lambda a: a >= 4, 2)),
        ("object_level", "recolor_area_le_2_to_6", gen_two_objs, filter_obj_area(lambda a: a <= 2, 6)),
        ("object_level", "keep_only_border_touching", gen_mixed_border_objs, filter_border(True)),
        ("object_level", "delete_border_touching", gen_mixed_border_objs, filter_border(False)),
        ("object_level", "fill_each_object_bbox", gen_l_shapes, fill_each_obj_bbox),
        ("object_level", "keep_area_ge_3", gen_two_objs, filter_obj_area(lambda a: a >= 3)),
        ("object_level", "recolor_each_object_size_mod9", gen_two_objs, lambda g: (lambda out: [out[r].__setitem__(c, min(9, len(comp))) for comp in connected_components(g) for r, c in comp] and out)(make_grid(*dims(g), 0))),
    ])

    # 12. count_based (12)
    cb_gen = lambda r: rand_grid(r, (4, 6), (4, 6), colors=r.sample(range(1, 9), 3), bg_prob=0.55)
    specs.extend([
        ("count_based", "row_nonzero_counts_1col", cb_gen, lambda g: [[sum(1 for v in row if v != 0)] for row in g]),
        ("count_based", "col_nonzero_counts_1row", cb_gen, lambda g: [[sum(1 for r in range(len(g)) if g[r][c] != 0) for c in range(len(g[0]))]]),
        ("count_based", "fill_grid_with_row_count", cb_gen, lambda g: [[sum(1 for v in row if v != 0)] * len(row) for row in g]),
        ("count_based", "fill_grid_with_col_count", cb_gen, lambda g: [[sum(1 for r in range(len(g)) if g[r][c] != 0) for c in range(len(g[0]))] for _ in range(len(g))]),
        ("count_based", "row_any_nonzero_mask_1col", lambda r: rand_grid(r, (5, 7), (4, 6), colors=[1, 2], bg_prob=0.78), lambda g: [[1 if any(v != 0 for v in row) else 0] for row in g]),
        ("count_based", "col_any_nonzero_mask_1row", lambda r: rand_grid(r, (4, 6), (5, 7), colors=[1, 2], bg_prob=0.78), lambda g: [[1 if any(g[r][c] != 0 for r in range(len(g))) else 0 for c in range(len(g[0]))]]),
        ("count_based", "sorted_unique_nonzero_1row", cb_gen, lambda g: [sorted({v for row in g for v in row if v != 0})]),
        ("count_based", "fill_all_with_majority_color", gen_distinct_freq, lambda g: make_grid(*dims(g), collections.Counter(v for row in g for v in row if v != 0).most_common(1)[0][0])),
        ("count_based", "fill_all_with_minority_color", gen_distinct_freq, lambda g: make_grid(*dims(g), min((c := collections.Counter(v for row in g for v in row if v != 0)), key=lambda k: (c[k], k)))),
        ("count_based", "drop_all_zero_rows", lambda r: (lambda g: g + [[0]*len(g[0])] + g[:1])(rand_grid(r, (2, 3), (4, 5), colors=[1, 2, 3], bg_prob=0.3)), lambda g: [row[:] for row in g if any(v != 0 for v in row)]),
        ("count_based", "drop_all_zero_cols", lambda r: transpose((lambda g: g + [[0]*len(g[0])] + g[:1])(rand_grid(r, (2, 3), (4, 5), colors=[1, 2, 3], bg_prob=0.3))), lambda g: transpose([row[:] for row in transpose(g) if any(v != 0 for v in row)])),
        ("count_based", "row_distinct_count_1col", cb_gen, lambda g: [[len({v for v in row if v != 0})] for row in g]),
    ])

    # 13. composition (12)
    specs.extend([
        ("composition", "rot90_then_swap_2_5", gen_two_fixed(2, 5), lambda g: [[5 if v == 2 else (2 if v == 5 else v) for v in r] for r in rot90(g)]),
        ("composition", "flip_h_then_add_border_9", lambda r: rand_grid(r, (3, 5), (3, 5), colors=[1, 2, 3, 4]), lambda g: add_border(9)(flip_h(g))),
        ("composition", "grav_down_then_rot90", grav_gen, lambda g: rot90(grav_down(g))),
        ("composition", "grav_left_then_recolor_nz_7", grav_gen, lambda g: [[7 if v != 0 else 0 for v in r] for r in grav_left(g)]),
        ("composition", "crop_nz_then_upscale_2x", gen_bbox_noise, lambda g: upscale(crop_all_nz(g), 2)),
        ("composition", "crop_nz_then_flip_v", gen_bbox_noise, lambda g: flip_v(crop_all_nz(g))),
        ("composition", "transpose_then_compress_left", grav_gen, lambda g: grav_left(transpose(g))),
        ("composition", "hollow_then_outline_8", gen_filled_rect, lambda g: outline_4(8)(hollow_nz(g))),
        ("composition", "tile_h_mirror_then_border_3", lambda r: rand_grid(r, (2, 3), (2, 3), colors=[1, 2, 4]), lambda g: add_border(3)([row + row[::-1] for row in g])),
        ("composition", "rot180_then_replace_eq_topleft_0", lambda r: rand_grid(r, (4, 5), (4, 5), colors=r.sample(range(1, 9), 3)),
         lambda g: (lambda h: [[0 if v == h[0][0] else v for v in r] for r in h])(rot180(g))),
        ("composition", "upscale_2x_then_border_4", lambda r: rand_grid(r, (2, 3), (2, 3), colors=[1, 2, 5]), lambda g: add_border(4)(upscale(g, 2))),
        ("composition", "keep_largest_then_crop", gen_two_objs, crop_largest_comp),
    ])

    # 14. stamp_template (12)
    def gen_spaced_markers(r, k=2, h_rng=(7, 9), w_rng=(7, 9), col=None):
        h, w = r.randint(*h_rng), r.randint(*w_rng)
        g = make_grid(h, w, 0)
        placed = []
        for _ in range(100):
            if len(placed) >= k:
                break
            rr, cc = r.randint(1, h - 2), r.randint(1, w - 2)
            if all(abs(rr - pr) + abs(cc - pc) >= 3 for pr, pc in placed):
                g[rr][cc] = col if col is not None else r.randint(1, 8)
                placed.append((rr, cc))
        return g

    def stamp_offsets(offsets, fill_col=None, keep_center=True):
        def _fn(g):
            h, w = dims(g)
            out = clone(g) if keep_center else make_grid(h, w, 0)
            for r in range(h):
                for c in range(w):
                    if g[r][c] != 0:
                        col = fill_col if fill_col is not None else g[r][c]
                        for dr, dc in offsets:
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < h and 0 <= nc < w:
                                out[nr][nc] = col
            return out
        return _fn

    specs.extend([
        ("stamp_template", "stamp_plus_same_color", gen_spaced_markers, stamp_offsets([(-1,0),(1,0),(0,-1),(0,1)])),
        ("stamp_template", "stamp_plus_color_4", gen_spaced_markers, stamp_offsets([(-1,0),(1,0),(0,-1),(0,1)], 4)),
        ("stamp_template", "stamp_x_diag_same_color", gen_spaced_markers, stamp_offsets([(-1,-1),(-1,1),(1,-1),(1,1)])),
        ("stamp_template", "stamp_x_diag_color_6", gen_spaced_markers, stamp_offsets([(-1,-1),(-1,1),(1,-1),(1,1)], 6)),
        ("stamp_template", "stamp_3x3_filled", gen_spaced_markers, stamp_offsets([(dr,dc) for dr in (-1,0,1) for dc in (-1,0,1)])),
        ("stamp_template", "stamp_3x3_hollow_ring", gen_spaced_markers, stamp_offsets([(dr,dc) for dr in (-1,0,1) for dc in (-1,0,1) if (dr,dc)!=(0,0)], 2)),
        ("stamp_template", "stamp_hbar_3", gen_spaced_markers, stamp_offsets([(0,-1),(0,1)])),
        ("stamp_template", "stamp_vbar_3", gen_spaced_markers, stamp_offsets([(-1,0),(1,0)])),
        ("stamp_template", "stamp_l_shape", gen_spaced_markers, stamp_offsets([(1,0),(0,1)])),
        ("stamp_template", "stamp_4_corners_only", gen_spaced_markers, stamp_offsets([(-1,-1),(-1,1),(1,-1),(1,1)], None, False)),
        ("stamp_template", "stamp_2x2_down_right", lambda r: gen_spaced_markers(r, 2, (6, 8), (6, 8)), stamp_offsets([(0,1),(1,0),(1,1)])),
        ("stamp_template", "stamp_cross_keep_center_replace_arms_9", gen_spaced_markers, stamp_offsets([(-1,0),(1,0),(0,-1),(0,1)], 9, True)),
    ])

    # 15. flood_fill (12)
    def enclosed_zero_comps(g):
        h, w = dims(g)
        seen = [[False] * w for _ in range(h)]
        q = collections.deque()
        for r in range(h):
            for c in (0, w - 1):
                if g[r][c] == 0 and not seen[r][c]:
                    seen[r][c] = True
                    q.append((r, c))
        for c in range(w):
            for r in (0, h - 1):
                if g[r][c] == 0 and not seen[r][c]:
                    seen[r][c] = True
                    q.append((r, c))
        while q:
            r, c = q.popleft()
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] and g[nr][nc] == 0:
                    seen[nr][nc] = True
                    q.append((nr, nc))
        holes = []
        for r in range(h):
            for c in range(w):
                if g[r][c] == 0 and not seen[r][c]:
                    q = collections.deque([(r, c)])
                    seen[r][c] = True
                    comp = []
                    while q:
                        cr, cc = q.popleft()
                        comp.append((cr, cc))
                        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] and g[nr][nc] == 0:
                                seen[nr][nc] = True
                                q.append((nr, nc))
                    holes.append(comp)
        return holes

    def gen_hollow_box(r, n_boxes=1, size=(7, 9)):
        h, w = r.randint(*size), r.randint(*size)
        g = make_grid(h, w, 0)
        colors = r.sample(range(1, 9), n_boxes)
        placed = 0
        for _ in range(120):
            if placed >= n_boxes:
                break
            rh, rw = r.randint(3, 5), r.randint(3, 5)
            if rh > h - 1 or rw > w - 1:
                continue
            r0, c0 = r.randint(0, h - rh), r.randint(0, w - rw)
            if any(g[rr][cc] != 0 for rr in range(max(0, r0-1), min(h, r0+rh+1)) for cc in range(max(0, c0-1), min(w, c0+rw+1))):
                continue
            place_rect(g, r0, c0, rh, rw, colors[placed], hollow=True)
            placed += 1
        return g

    def fill_holes(col=None, which="all"):
        def _fn(g):
            out = clone(g)
            holes = enclosed_zero_comps(g)
            if not holes:
                return out
            if which == "largest":
                holes = [max(holes, key=len)]
            elif which == "smallest":
                holes = [min(holes, key=len)]
            for comp in holes:
                if col is not None:
                    c = col
                else:
                    r0, c0 = comp[0]
                    c = next(g[r0+dr][c0+dc] for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)] if g[r0+dr][c0+dc] != 0)
                for r, cc in comp:
                    out[r][cc] = c
            return out
        return _fn

    def gen_two_diff_boxes(r):
        while True:
            g = gen_hollow_box(r, 2, (9, 10))
            holes = enclosed_zero_comps(g)
            if len(holes) == 2 and len(holes[0]) != len(holes[1]):
                return g

    def fill_holes_erase_border(col):
        def _fn(g):
            out = make_grid(*dims(g), 0)
            for comp in enclosed_zero_comps(g):
                for r, c in comp:
                    out[r][c] = col
            return out
        return _fn

    def gen_box_with_seed(r):
        g = gen_hollow_box(r, 1, (7, 8))
        holes = enclosed_zero_comps(g)
        if holes:
            sr, sc = r.choice(holes[0])
            g[sr][sc] = 9
        return g

    def fill_box_with_seed(g):
        out = clone(g)
        # find non-zero seed surrounded by zeros/border inside box
        h, w = dims(g)
        for r in range(h):
            for c in range(w):
                if g[r][c] == 9:
                    q = collections.deque([(r, c)])
                    vis = {(r, c)}
                    while q:
                        cr, cc = q.popleft()
                        out[cr][cc] = 9
                        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in vis and g[nr][nc] == 0:
                                vis.add((nr, nc))
                                q.append((nr, nc))
                    return out
        return out

    specs.extend([
        ("flood_fill", "fill_box_interior_4", lambda r: gen_hollow_box(r, 1), fill_holes(4)),
        ("flood_fill", "fill_box_interior_7", lambda r: gen_hollow_box(r, 1), fill_holes(7)),
        ("flood_fill", "fill_box_interior_border_color", lambda r: gen_hollow_box(r, 1), fill_holes(None)),
        ("flood_fill", "fill_multi_box_interior_2", lambda r: gen_hollow_box(r, 2, (9, 10)), fill_holes(2)),
        ("flood_fill", "fill_multi_box_border_color", lambda r: gen_hollow_box(r, 2, (9, 10)), fill_holes(None)),
        ("flood_fill", "fill_largest_hole_8", gen_two_diff_boxes, fill_holes(8, "largest")),
        ("flood_fill", "fill_smallest_hole_6", gen_two_diff_boxes, fill_holes(6, "smallest")),
        ("flood_fill", "fill_hole_erase_border_3", lambda r: gen_hollow_box(r, 1), fill_holes_erase_border(3)),
        ("flood_fill", "fill_hole_from_seed_9", gen_box_with_seed, fill_box_with_seed),
        ("flood_fill", "fill_exterior_with_1", lambda r: gen_hollow_box(r, 1),
         lambda g: (lambda hset: [[g[r][c] if (g[r][c] != 0 or (r, c) in hset) else 1 for c in range(len(g[0]))] for r in range(len(g))])(set(p for h in enclosed_zero_comps(g) for p in h))),
        ("flood_fill", "fill_multi_box_hole_erase_border", lambda r: gen_hollow_box(r, 2, (9, 10)), fill_holes_erase_border(5)),
        ("flood_fill", "fill_exterior_with_8_multi", lambda r: gen_hollow_box(r, 2, (9, 10)),
         lambda g: (lambda hset: [[g[r][c] if (g[r][c] != 0 or (r, c) in hset) else 8 for c in range(len(g[0]))] for r in range(len(g))])(set(p for h in enclosed_zero_comps(g) for p in h))),
    ])

    # 16. denoise_filter (12)
    def gen_noisy_obj(r, n_noise=2):
        g = rand_objects_grid(r, n_objs=2, size=(6, 8), distinct_colors=False)
        h, w = dims(g)
        zeros = [(rr, cc) for rr in range(h) for cc in range(w) if g[rr][cc] == 0]
        r.shuffle(zeros)
        added = 0
        for rr, cc in zeros:
            if all(g[rr+dr][cc+dc] == 0 for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)] if 0 <= rr+dr < h and 0 <= cc+dc < w):
                g[rr][cc] = r.randint(1, 8)
                added += 1
                if added >= n_noise:
                    break
        return g

    def denoise_4(g):
        h, w = dims(g)
        out = clone(g)
        for r in range(h):
            for c in range(w):
                if g[r][c] != 0 and not any(0 <= r+dr < h and 0 <= c+dc < w and g[r+dr][c+dc] != 0 for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]):
                    out[r][c] = 0
        return out

    def denoise_8(g):
        h, w = dims(g)
        out = clone(g)
        for r in range(h):
            for c in range(w):
                if g[r][c] != 0 and not any(0 <= r+dr < h and 0 <= c+dc < w and g[r+dr][c+dc] != 0 for dr in (-1,0,1) for dc in (-1,0,1) if (dr,dc)!=(0,0)):
                    out[r][c] = 0
        return out

    def majority_replace_isolated(g):
        h, w = dims(g)
        out = clone(g)
        for r in range(h):
            for c in range(w):
                nbs = [g[r+dr][c+dc] for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)] if 0 <= r+dr < h and 0 <= c+dc < w]
                if nbs:
                    cnt = collections.Counter(nbs)
                    maj, mcnt = cnt.most_common(1)[0]
                    if mcnt >= 3 and g[r][c] != maj:
                        out[r][c] = maj
        return out

    def gen_speckled(r):
        bg = r.choice([1, 2, 3])
        g = make_grid(r.randint(5, 6), r.randint(5, 6), bg)
        pts = r.sample([(rr, cc) for rr in range(1, len(g)-1) for cc in range(1, len(g[0])-1)], 2)
        for rr, cc in pts:
            g[rr][cc] = r.choice([6, 7, 8, 9])
        return g

    def fill_h_gap(g):
        h, w = dims(g)
        out = clone(g)
        for r in range(h):
            for c in range(1, w - 1):
                if g[r][c] == 0 and g[r][c-1] != 0 and g[r][c-1] == g[r][c+1]:
                    out[r][c] = g[r][c-1]
        return out

    def fill_v_gap(g):
        return transpose(fill_h_gap(transpose(g)))

    def fill_4_surrounded(g):
        h, w = dims(g)
        out = clone(g)
        for r in range(1, h - 1):
            for c in range(1, w - 1):
                if g[r][c] == 0:
                    nbs = [g[r-1][c], g[r+1][c], g[r][c-1], g[r][c+1]]
                    if nbs[0] != 0 and len(set(nbs)) == 1:
                        out[r][c] = nbs[0]
        return out

    def gen_gap_h(r):
        h, w = 5, 6
        g = make_grid(h, w, 0)
        for rr in r.sample(range(h), 2):
            col = r.randint(1, 8)
            c = r.randint(1, w - 2)
            g[rr][c - 1] = col
            g[rr][c + 1] = col
        return g

    def gen_hole_plus(r):
        h, w = 5, 5
        g = make_grid(h, w, 0)
        rr, cc = r.randint(1, 3), r.randint(1, 3)
        col = r.randint(1, 8)
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            g[rr + dr][cc + dc] = col
        return g

    def keep_h_pairs(g):
        h, w = dims(g)
        out = make_grid(h, w, 0)
        for r in range(h):
            for c in range(w):
                if g[r][c] != 0 and ((c > 0 and g[r][c-1] == g[r][c]) or (c < w-1 and g[r][c+1] == g[r][c])):
                    out[r][c] = g[r][c]
        return out

    def keep_v_pairs(g):
        return transpose(keep_h_pairs(transpose(g)))

    specs.extend([
        ("denoise_filter", "remove_isolated_4nb", lambda r: gen_noisy_obj(r, 2), denoise_4),
        ("denoise_filter", "remove_isolated_8nb", lambda r: gen_noisy_obj(r, 2), denoise_8),
        ("denoise_filter", "replace_speckle_majority_4nb", gen_speckled, majority_replace_isolated),
        ("denoise_filter", "fill_1cell_h_gap", gen_gap_h, fill_h_gap),
        ("denoise_filter", "fill_1cell_v_gap", lambda r: transpose(gen_gap_h(r)), fill_v_gap),
        ("denoise_filter", "fill_4nb_surrounded_zero", gen_hole_plus, fill_4_surrounded),
        ("denoise_filter", "keep_horizontal_same_pairs", lambda r: rand_grid(r, (4, 6), (5, 7), colors=[1, 2], bg_prob=0.55), keep_h_pairs),
        ("denoise_filter", "keep_vertical_same_pairs", lambda r: rand_grid(r, (5, 7), (4, 6), colors=[1, 2], bg_prob=0.55), keep_v_pairs),
        ("denoise_filter", "keep_ge2_same_4nb", lambda r: gen_noisy_obj(r, 3),
         lambda g: [[g[r][c] if (g[r][c] != 0 and sum(1 for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)] if 0 <= r+dr < len(g) and 0 <= c+dc < len(g[0]) and g[r+dr][c+dc] == g[r][c]) >= 2) else 0 for c in range(len(g[0]))] for r in range(len(g))]),
        ("denoise_filter", "zero_minority_color", gen_distinct_freq,
         lambda g: (lambda mn: [[0 if v == mn else v for v in r] for r in g])(min((cnt := collections.Counter(v for r in g for v in r if v != 0)), key=lambda k: (cnt[k], k)))),
        ("denoise_filter", "remove_isolated_and_recolor_5", lambda r: gen_noisy_obj(r, 2),
         lambda g: [[5 if v != 0 else 0 for v in r] for r in denoise_4(g)]),
        ("denoise_filter", "denoise_4_then_crop", lambda r: gen_noisy_obj(r, 2), lambda g: crop_all_nz(denoise_4(g))),
    ])

    assert len(specs) == 200, f"Expected 200 specs, got {len(specs)}"
    return specs


def main() -> None:
    rng = random.Random(20261227)
    specs = make_specs(rng)
    puzzles = []
    for idx, (family, rule_name, gen_fn, rule_fn) in enumerate(specs, 1):
        pid = f"arc200-{idx:03d}"
        p = build_puzzle(rng, pid, family, rule_name, gen_fn, rule_fn)
        puzzles.append(p)

    # Check exact prompt overlap with Dev 28
    dev_data = json.loads(DEV28_PROMPTS_PATH.read_text(encoding="utf-8"))
    dev_hashes = {
        hashlib.sha256(d["prompt"].strip().encode("utf-8")).hexdigest()
        for d in dev_data
        if d.get("kind") == "arc"
    }
    overlaps = sum(
        1 for p in puzzles if hashlib.sha256(p["prompt"].strip().encode("utf-8")).hexdigest() in dev_hashes
    )
    assert overlaps == 0, f"Found {overlaps} prompt overlaps with Dev 28 ARC!"

    # Check uniqueness within ARC-200
    internal_hashes = {hashlib.sha256(p["prompt"].strip().encode("utf-8")).hexdigest() for p in puzzles}
    assert len(internal_hashes) == 200, f"Duplicate prompts inside ARC-200: {len(internal_hashes)}"

    out_path = OUT_DIR / "arc_200.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for p in puzzles:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    fam_counts = collections.Counter(p["family"] for p in puzzles)
    print(f"OK: wrote {len(puzzles)} puzzles to {out_path}")
    print(f"Families ({len(fam_counts)}): {dict(fam_counts)}")
    print(f"Dev28 ARC exact-prompt overlap: {overlaps}")


if __name__ == "__main__":
    main()
