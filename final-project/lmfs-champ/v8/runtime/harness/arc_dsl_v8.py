"""Finite synthesis over public grids. Search by depth, abstain on ambiguity."""

import json
import time
from functools import lru_cache
from itertools import product


def grid(rows):
    return tuple(map(tuple, rows))


def rotate(g):
    return grid(zip(*g[::-1]))


def view(g, k):
    if k >= 4:
        g = g[::-1]
    for _ in range(k % 4):
        g = rotate(g)
    return g


def cells(g):
    return product(range(len(g)), range(len(g[0])))


def bounds(points):
    r, c = zip(*points)
    return min(r), max(r) + 1, min(c), max(c) + 1


def components(g, check):
    h, w = len(g), len(g[0])
    seen = set()
    for p in cells(g):
        if p in seen:
            continue
        check()
        color = g[p[0]][p[1]]
        part = [p]
        seen.add(p)
        edge = False
        for i, j in part:
            edge |= i in (0, h - 1) or j in (0, w - 1)
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if (
                    0 <= a < h
                    and 0 <= b < w
                    and g[a][b] == color
                    and (a, b) not in seen
                ):
                    seen.add((a, b))
                    part.append((a, b))
        yield color, part, edge


def solve_arc_cpu(pairs, test_input, budget_ms=180):
    end = time.monotonic() + min(165, budget_ms * 0.92) / 1000

    def check():
        if time.monotonic() >= end:
            raise TimeoutError

    if not pairs or any(
        not g
        or not g[0]
        or max(len(g), len(g[0])) > 30
        or any(
            len(row) != len(g[0])
            or any(type(x) is not int or not 0 <= x <= 9 for x in row)
            for row in g
        )
        for g in [test_input, *[z for pair in pairs for z in pair]]
    ):
        return None
    xs, ys = zip(*[(grid(x), grid(y)) for x, y in pairs])
    inputs = xs + (grid(test_input),)
    palette = sorted({v for g in ys for row in g for v in row if v})

    @lru_cache(64)
    def masks(g):
        parts = list(components(g, check))
        objects = [p for c, p, e in parts if c]
        holes = {q for c, p, e in parts if not c and not e for q in p}
        m = {"holes": holes, "all": {q for p in objects for q in p}}
        if objects:
            sizes = list(map(len, objects))
            for c, p, e in parts:
                if not c:
                    continue
                tags = [
                    "edge" if e else "inner",
                    "color" + str(c),
                    "area" + str(len(p)),
                ]
                if len(p) == min(sizes):
                    tags.append("small")
                if len(p) == max(sizes):
                    tags.append("large")
                if holes:
                    a, b, l, r = bounds(p)
                    if any(a < i < b - 1 and l < j < r - 1 for i, j in holes):
                        tags.append("ring")
                for tag in tags:
                    m.setdefault(tag, set()).update(p)
        return m

    def apply(g, op):
        check()
        name, *args = op
        h, w = len(g), len(g[0])
        if name == "view":
            return view(g, *args)
        if name == "complete":
            t = view(g, *args)
            if len(t) != h:
                return
            return grid([a or b for a, b in zip(u, v)] for u, v in zip(g, t))
        if name in ("slide", "gravity"):
            k = args[0]
            rows = []
            for row in view(g, k):
                seq = (
                    tuple(filter(bool, row))
                    if name == "gravity"
                    else row[
                        : len(row) - next((i for i, x in enumerate(row[::-1]) if x), 0)
                    ]
                )
                rows.append((0,) * (len(row) - len(seq)) + seq)
            return view(tuple(rows), (-k) % 4)
        if name == "corner":
            a, b, k = args
            if h < a or w < b:
                return
            i, j = (h - a if k & 1 else 0), (w - b if k & 2 else 0)
            return tuple(row[j : j + b] for row in g[i : i + a])
        if name in ("scale", "tile"):
            a, b = args
            if h * a > 30 or w * b > 30:
                return
            if name == "tile":
                return tuple(row * b for row in g) * a
            return tuple(
                tuple(x for x in row for _ in range(b)) for row in g for _ in range(a)
            )
        if name == "overlay":
            k, mode, color = args
            t = grid(zip(*g)) if k else g
            n = len(t) // 2
            if not n or (len(t) % 2 and len(set(t[n])) != 1):
                return
            merged = grid(
                [
                    color if mode & (1 << (2 * bool(x) + bool(y))) else 0
                    for x, y in zip(a, b)
                ]
                for a, b in zip(t[:n], t[-n:])
            )
            return grid(zip(*merged)) if k else merged
        if name == "marker":
            marker, src, dst = args
            if not any(marker in row for row in g):
                return g
            return grid([dst if x == src else x for x in row] for row in g)
        mask = masks(g).get(args[0], set())
        if name == "crop":
            if not mask:
                return
            a, b, l, r = bounds(mask)
            return tuple(row[l:r] for row in g[a:b])
        if name == "keep":
            return grid(
                [v if (i, j) in mask else 0 for j, v in enumerate(row)]
                for i, row in enumerate(g)
            )
        out = list(map(list, g))
        for i, j in mask:
            out[i][j] = args[1]
        return grid(out)

    def rules():
        for k in range(8):
            yield "view", k
            if k:
                yield "complete", k
            if k < 4:
                yield "slide", k
                yield "gravity", k
        for tag in sorted(set().union(*(masks(g) for g in xs))):
            yield "crop", tag
            yield "keep", tag
            for c in [0] + palette:
                yield "paint", tag, c
        for k, mode, c in product(range(2), (8, 14, 6, 4, 2), palette):
            yield "overlay", k, mode, c
        shapes = {(len(y), len(y[0])) for y in ys}
        if len(shapes) == 1:
            a, b = next(iter(shapes))
            for k in range(4):
                yield "corner", a, b, k
        for a, b in product(range(1, 5), repeat=2):
            yield "tile", a, b
            yield "scale", a, b
        colors = sorted({v for g in xs for row in g for v in row if v})
        for m, s, c in product(colors, colors, [0] + palette):
            if m != s and s != c:
                yield "marker", m, s, c

    answers = {}
    seen = set()
    frontier = []

    def run(gs, op, prefix=()):
        result = []
        for i, g in enumerate(gs):
            v = apply(g, op)
            if not v or (prefix and i < len(ys) and v != ys[i]):
                return
            result.append(v)
        sig = tuple(result)
        if sig in seen:
            return
        seen.add(sig)
        if sig[:-1] == ys:
            answers[sig[-1]] = prefix + (op,)
        elif (
            not prefix
            and len(frontier) < 48
            and op[0] not in ("tile", "scale", "marker", "overlay")
        ):
            frontier.append((sig, op))

    try:
        ops = list(rules())
        for op in ops:
            run(inputs, op)
        if not answers:
            for op in ops[:100]:
                for gs, first in frontier:
                    run(gs, op, (first,))
    except TimeoutError:
        pass
    finally:
        masks.cache_clear()
    if len(answers) == 1:
        out, rule = next(iter(answers.items()))
        return dict(output=list(map(list, out)), rule=str(rule), passed=len(xs))
    return None


def invariant_choice(pairs, test, votes):
    """Use only invariants shared by every demonstration, never answer labels."""

    def traits(x, y):
        x, y = grid(x), grid(y)
        t = {("size", len(y), len(y[0]))}
        if (len(x), len(x[0])) == (len(y), len(y[0])):
            t.add("same")
        if set(sum(y, ())) <= set(sum(x, ())):
            t.add("palette")
        count = lambda g: sum(bool(c) for c, _, _ in components(g, lambda: None))
        if count(x) == count(y):
            t.add("components")
        for k in range(1, 8):
            if view(y, k) == y:
                t.add(k)
        return t

    required = set.intersection(*(traits(x, y) for x, y in pairs))
    eligible = [
        s
        for s, n in votes.items()
        if n == max(votes.values()) and required <= traits(test, json.loads(s))
    ]
    return eligible[0] if len(eligible) == 1 else None
