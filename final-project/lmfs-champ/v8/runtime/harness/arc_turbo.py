"""Bounded ARC synthesis. Keys encode the complete program shared across examples."""

from collections import Counter
from functools import cached_property, partial
from time import monotonic

from harness import v9

CROSS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def points(h, w):
    return ((i, j) for i in range(h) for j in range(w))


def components(cells):
    todo = set(cells)
    while todo:
        group = [todo.pop()]
        for i, j in group:
            for a, b in CROSS:
                p = i + a, j + b
                if p in todo:
                    todo.remove(p)
                    group.append(p)
        yield group


def holes(empty, h, w):
    return {
        p
        for group in components(empty)
        if all(0 < i < h - 1 and 0 < j < w - 1 for i, j in group)
        for p in group
    }


def crop(g, group):
    x, y = zip(*group)
    return [row[min(y) : max(y) + 1] for row in g[min(x) : max(x) + 1]]


def objects(g, bg, colors, same, target, learned, deadline):
    h, w = len(g), len(g[0])
    fg = {(i, j): g[i][j] for i, j in points(h, w) if g[i][j] != bg}
    if not fg:
        return
    box = crop(g, fg)
    yield ("crop",), box
    yield ("crop_mirror",), [row[::-1] for row in box]
    yield ("crop_rotate",), [list(row) for row in zip(*box[::-1])]
    groups = list(components(fg))
    counts = Counter(fg.values())
    for name, score in [
        ("largest", len),
        ("smallest", lambda s: -len(s)),
        ("most_colors", lambda s: len({fg[p] for p in s})),
        (
            "unique_color",
            lambda s: int(len({fg[p] for p in s}) == 1 and counts[fg[s[0]]] == len(s)),
        ),
        ("hollow", lambda s: int(any_hole(crop(g, s), bg))),
    ]:
        if monotonic() >= deadline:
            return
        scores = list(map(score, groups))
        best = max(scores)
        if scores.count(best) == 1 and (best or name == "smallest"):
            yield (name,), crop(g, groups[scores.index(best)])
    if not same:
        return
    empty = set(points(h, w)) - fg.keys()
    for name, mask in [
        ("holes", holes(empty, h, w)),
        ("outline", {(i + a, j + b) for i, j in fg for a, b in CROSS} & empty),
    ]:
        if mask:
            for c in colors:
                out = [r[:] for r in g]
                for i, j in mask:
                    out[i][j] = c
                yield (name, c), out
    ranks = {
        size: i for i, size in enumerate(sorted(set(map(len, groups)), reverse=True))
    }
    for name in ("rank", "count", "neighbor"):
        if monotonic() >= deadline:
            return
        out = [r[:] for r in g]
        table = learned.setdefault((bg, name), {})
        valid = True
        parts = groups
        if name == "neighbor":
            parts = [
                part for c in counts for part in components(p for p in fg if fg[p] == c)
            ]
        for group in parts:
            key = len(group)
            if name == "rank":
                key = ranks[key]
            if name == "neighbor":
                around = Counter(
                    fg[i + a, j + b]
                    for i, j in group
                    for a, b in CROSS
                    if (i + a, j + b) in fg and fg[i + a, j + b] != fg[i, j]
                )
                if not around:
                    continue
                key = around.most_common(1)[0][0]
            if target is not None:
                i, j = group[0]
                table.setdefault(key, target[i][j])
            if key not in table:
                valid = False
                break
            for i, j in group:
                out[i][j] = table[key]
        if valid:
            yield (name,), out
    for marker in counts:
        if monotonic() >= deadline:
            return
        template = [p for p in fg if fg[p] != marker]
        if not template:
            continue
        block = crop(g, template)
        if any(marker in row for row in block):
            continue
        for center in (False, True):
            out = [r[:] for r in g]
            for (i, j), c in fg.items():
                if c != marker:
                    continue
                if monotonic() >= deadline:
                    return
                out[i][j] = bg
                for a, b in points(len(block), len(block[0])):
                    x = i + a - center * (len(block) // 2)
                    y = j + b - center * (len(block[0]) // 2)
                    if 0 <= x < h and 0 <= y < w and block[a][b] != bg:
                        out[x][y] = block[a][b]
            yield ("stamp", marker, center), out


def any_hole(g, bg):
    h, w = len(g), len(g[0])
    return bool(holes(((i, j) for i, j in points(h, w) if g[i][j] == bg), h, w))


def lines(g, bg, deadline):
    h, w = len(g), len(g[0])
    for wall in [None, *sorted({c for row in g for c in row} - {bg})]:
        for vertical, reverse in points(2, 2):
            if monotonic() >= deadline:
                return
            out = []
            for row in zip(*g) if vertical else g:
                line = []
                chunk = []
                for c in [*row, wall]:
                    if c == wall:
                        line.extend(
                            sorted(chunk, key=lambda x: x != bg, reverse=bool(reverse))
                        )
                        line.append(c)
                        chunk = []
                    else:
                        chunk.append(c)
                out.append(line[:-1])
            yield (
                ("gravity", vertical, reverse, wall),
                [list(r) for r in zip(*out)] if vertical else out,
            )
    for dirs in ((0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 1, 2, 3)):
        out = [r[:] for r in g]
        for d in dirs:
            if monotonic() >= deadline:
                return
            a, b = ((0, 1), (1, 0), (1, 1), (1, -1))[d]
            for i, j in points(h, w):
                c = g[i][j]
                if c == bg:
                    continue
                x, y = i + a, j + b
                while 0 <= x < h and 0 <= y < w and g[x][y] == bg:
                    x += a
                    y += b
                if 0 <= x < h and 0 <= y < w and g[x][y] == c:
                    while (i, j) != (x, y):
                        out[i][j] = c
                        i += a
                        j += b
        yield ("connect", dirs), out


def inpaint(g, markers, deadline):
    h, w = len(g), len(g[0])
    transforms = {
        "horizontal": lambda i, j: (h - 1 - i, j),
        "vertical": lambda i, j: (i, w - 1 - j),
        "180": lambda i, j: (h - 1 - i, w - 1 - j),
    }
    if h == w:
        transforms.update(
            {
                "90": lambda i, j: (j, h - 1 - i),
                "diagonal": lambda i, j: (j, i),
                "anti": lambda i, j: (h - 1 - j, w - 1 - i),
            }
        )
    for marker in markers:
        missing = [p for p in points(h, w) if g[p[0]][p[1]] == marker]
        if not missing:
            continue

        def restore(key, marker=marker, missing=missing):
            known = {}
            for i, j in points(h, w):
                c = g[i][j]
                if c != marker and known.setdefault(key(i, j), c) != c:
                    return
            out = [r[:] for r in g]
            for i, j in missing:
                if key(i, j) not in known:
                    return
                out[i][j] = known[key(i, j)]
            return out

        for name, f in transforms.items():
            if monotonic() >= deadline:
                return

            def orbit(i, j, f=f, name=name):
                p = f(i, j)
                return (
                    min((i, j), p, f(*p), f(*f(*p))) if name == "90" else min((i, j), p)
                )

            out = restore(orbit)
            if out:
                yield ("inpaint", marker, name), out

        # Prune periods with contradictions on a single axis before combining them.
        def periods(rows, marker=marker):
            n = len(rows)
            for step in range(1, n + 1):
                if monotonic() >= deadline:
                    return
                if all(
                    x == y or marker in (x, y)
                    for r, s in zip(rows, rows[step:])
                    for x, y in zip(r, s)
                ):
                    yield step

        widths = list(periods(list(zip(*g))))
        for a in periods(g):
            for b in widths:
                if monotonic() >= deadline:
                    return
                if a * 2 > h and b * 2 > w:
                    continue
                out = restore(lambda i, j, a=a, b=b: (i % a, j % b))
                if out:
                    yield ("periodic", marker, a, b), out
                    return


def programs(g, bg, colors, shape, target, learned, deadline):
    h, w = len(g), len(g[0])
    H, W = shape
    same = (H, W) == (h, w)
    if H >= h and W >= w and not same:
        if H % h == W % w == 0:
            a, b = H // h, W // w
            if a == b:
                yield (
                    ("scale", a),
                    [[c for c in row for _ in range(a)] for row in g for _ in range(a)],
                )
            yield (
                ("tile", a, b),
                [[g[i % h][j % w] for j in range(W)] for i in range(H)],
            )
            yield (
                ("checker", a, b),
                [
                    [
                        g[i % h][j % w] if (i // h + j // w) % 2 == 0 else bg
                        for j in range(W)
                    ]
                    for i in range(H)
                ],
            )
        yield (
            ("periodic_size", H, W),
            [[g[i % h][j % w] for j in range(W)] for i in range(H)],
        )
        return
    if not same and h % H == w % W == 0 and h // H == w // W:
        k = h // H
        yield (
            ("mode", k),
            [
                [
                    Counter(
                        g[i * k + a][j * k + b] for a, b in points(k, k)
                    ).most_common(1)[0][0]
                    for j in range(W)
                ]
                for i in range(H)
            ],
        )
    for n, m in [(1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (4, 1), (2, 2)]:
        if (h, w) != (n * (H + 1) - 1, m * (W + 1) - 1):
            continue
        if any(len(set(g[i])) != 1 for i in range(H, h, H + 1)) or any(
            len({r[j] for r in g}) != 1 for j in range(W, w, W + 1)
        ):
            continue
        cells = [
            [g[i + a * (H + 1)][j + b * (W + 1)] for a, b in points(n, m)]
            for i, j in points(H, W)
        ]

        def grid(fn, cells=cells):
            vals = list(map(fn, cells))
            return [vals[i : i + W] for i in range(0, len(vals), W)]

        for rev in (False, True):
            yield (
                ("overlay", n, m, rev),
                grid(
                    lambda s, rev=rev: next(
                        (c for c in s[:: (-1 if rev else 1)] if c != bg), bg
                    )
                ),
            )
        for name, fn in [
            ("xor", lambda s: s.count(bg) % 2 != len(s) % 2),
            ("and", lambda s: bg not in s),
            ("or", lambda s: s.count(bg) < len(s)),
            ("nor", lambda s: s.count(bg) == len(s)),
            ("majority", lambda s: s.count(bg) * 2 < len(s)),
            ("diff", lambda s: s[0] != bg and all(c == bg for c in s[1:])),
            ("different", lambda s: len(set(s)) > 1),
        ]:
            mask = grid(fn)
            for c in colors:
                yield (name, n, m, c), [[c if t else bg for t in r] for r in mask]
    yield from objects(g, bg, colors, same, target, learned, deadline)
    if same:
        yield from lines(g, bg, deadline)


def solve_arc_cpu(pairs, test_input, budget_ms=135):
    start = monotonic()
    end = start + min(135, budget_ms) / 1000
    if not pairs or not v9.trial("ARC_DSL_TURBO"):
        return

    def shape(g):
        return len(g), len(g[0])

    for g in [test_input] + [g for x, y in pairs for g in (x, y)]:
        if (
            monotonic() >= end
            or not g
            or not g[0]
            or max(shape(g)) > 30
            or any(
                len(r) != len(g[0]) or any(type(c) != int or not 0 <= c <= 9 for c in r)
                for r in g
            )
        ):
            return
    seen = {}
    for x, y in pairs:
        k = tuple(map(tuple, x))
        if seen.setdefault(k, y) != y or monotonic() >= end:
            return
    try:
        fast = _search(pairs, test_input, start, end, fast=True)
        if fast:
            return fast
        _check(end)
        original = _legacy(pairs, test_input, start, end)
        if original:
            return original
        return _search(pairs, test_input, start, end, fast=False)
    except TimeoutError:
        return


def _legacy(pairs, test_input, start, end):
    def shape(g):
        return len(g), len(g[0])

    colors = sorted({c for _, y in pairs for r in y for c in r})
    markers = set.intersection(
        *[{a for r, s in zip(x, y) for a, b in zip(r, s) if a != b} for x, y in pairs]
    )
    markers = {
        m
        for m in markers
        if all(
            all(a == b or a == m for r, s in zip(x, y) for a, b in zip(r, s))
            for x, y in pairs
        )
    }
    learned = {}
    active = None
    for g, target in [*pairs, (test_input, None)]:
        if monotonic() >= end:
            return
        h, w = shape(g)
        if target is not None:
            shapes = [shape(target)]
        else:
            shapes = [(h, w)]
            for bg, key in active:
                op = key[0]
                if op in ("scale", "tile", "checker"):
                    shapes.append((h * key[1], w * key[-1]))
                elif op == "periodic_size":
                    shapes.append(key[1:])
                elif op == "mode":
                    shapes.append((h // key[1], w // key[1]))
                elif op in (
                    "overlay",
                    "xor",
                    "and",
                    "or",
                    "nor",
                    "majority",
                    "diff",
                    "different",
                ):
                    shapes.append(((h + 1) // key[1] - 1, (w + 1) // key[2] - 1))
        matches = {}

        def candidates(g, target, active, shapes):
            h, w = shape(g)
            for bg in dict.fromkeys(
                (0, Counter(c for row in g for c in row).most_common(1)[0][0])
            ):
                if active is not None and not any(b == bg for b, k in active):
                    continue
                for size in dict.fromkeys(shapes):
                    if min(size) < 1 or max(size) > 30:
                        continue
                    for key, out in programs(g, bg, colors, size, target, learned, end):
                        yield (bg, key), out
            if (
                (h, w) in shapes
                and markers
                and (active is None or any(b is None for b, k in active))
            ):
                for key, out in inpaint(g, markers, end):
                    yield (None, key), out

        for key, out in candidates(g, target, active, shapes):
            if monotonic() >= end:
                return
            if active is not None and key not in active:
                continue
            if target is None:
                return {
                    "rule": "turbo_" + key[1][0],
                    "output": out,
                    "elapsed_ms": (monotonic() - start) * 1000,
                }
            if out == target:
                matches[key] = True
        if not matches:
            return
        active = matches


DIAG = ((1, 1), (-1, -1), (1, -1), (-1, 1))
ALL = CROSS + DIAG


def _check(end):
    if monotonic() >= end:
        raise TimeoutError


def _size(g):
    return len(g), len(g[0])


def _bounds(group):
    rows, cols = zip(*group)
    return min(rows), min(cols), max(rows), max(cols)


class _Scene:
    """Cache input-only features for the lifetime of one background hypothesis."""

    def __init__(self, g, bg, end):
        self.g, self.bg, self.end = g, bg, end
        self.h, self.w = _size(g)

    @cached_property
    def fg(self):
        return {
            (i, j): c
            for i, row in enumerate(self.g)
            for j, c in enumerate(row)
            if c != self.bg
        }

    @cached_property
    def groups(self):
        return sorted(components(self.fg), key=min)

    @cached_property
    def mono(self):
        by_color = {}
        for p, c in self.fg.items():
            by_color.setdefault(c, []).append(p)
        return sorted(
            (s for cells in by_color.values() for s in components(cells)), key=min
        )

    def inside(self, i, j):
        return 0 <= i < self.h and 0 <= j < self.w

    def blank(self):
        return [[self.bg] * self.w for _ in self.g]


def _search(pairs, test, start, end, fast):
    # Fit parameters once. Reapply the same target-free operation to every
    # training input, including the example used to propose the parameters.
    _check(end)
    x = pairs[0][0]
    mode = Counter(c for row in x for c in row).most_common(1)[0][0]
    for bg in dict.fromkeys((0, mode)):
        scenes = [(_Scene(g, bg, end), t) for g, t in pairs]
        query = _Scene(test, bg, end)
        for name, op in (_fast if fast else _rules)(scenes):
            for scene, target in scenes:
                _check(end)
                if op(scene) != target:
                    break
            else:
                _check(end)
                out = op(query)
                _check(end)
                if out and out[0] and max(_size(out)) <= 30:
                    return {
                        "rule": "turbo_" + name,
                        "output": out,
                        "elapsed_ms": (monotonic() - start) * 1000,
                    }


def _expand(s, axis, rotate):
    g = s.g
    flipped = [r[::-1] for r in g]
    if axis == 0:
        return [r + t for r, t in zip(g, flipped[::-1] if rotate else flipped)]
    if axis == 1:
        return g + (flipped[::-1] if rotate else g[::-1])
    top = [r + t for r, t in zip(g, flipped)]
    return top + top[::-1]


def _shift(s, shifts):
    out = s.blank()
    for (i, j), c in s.fg.items():
        if c not in shifts and None not in shifts:
            return
        a, b = shifts.get(c, shifts.get(None))
        x, y = i + a, j + b
        if not s.inside(x, y) or out[x][y] != s.bg:
            return
        out[x][y] = c
    return out


def _unit(s):
    def period(rows):
        n = len(rows)
        return next(k for k in range(1, n + 1) if n % k == 0 and rows[k:] == rows[:-k])

    h, w = period(s.g), period(list(zip(*s.g)))
    return [r[:w] for r in s.g[:h]]


def _fast(scenes):
    s, y = scenes[0]
    h, w = s.h, s.w
    for axis, shape in enumerate(((h, 2 * w), (2 * h, w), (2 * h, 2 * w))):
        if _size(y) == shape:
            for rotate in range(1 if axis == 2 else 2):
                yield (
                    (
                        "halfturn_concat"
                        if rotate
                        else ("mirror_x", "mirror_y", "kaleidoscope")[axis]
                    ),
                    partial(_expand, axis=axis, rotate=rotate),
                )
    if _size(y) != (h, w):
        if h % len(y) == w % len(y[0]) == 0:
            yield "unit", _unit
        return
    # With a single dot, the changed adjacent pixels specify the rays.
    # Restrict the hypothesis to conventional axes and crosses.
    if len(s.fg) == 1:
        (i, j), color = next(iter(s.fg.items()))
        if y[i][j] == color:
            dirs = tuple(
                (a, b)
                for a, b in ALL
                if s.inside(i + a, j + b) and y[i + a][j + b] != s.bg
            )
            if len(dirs) == 1 or dirs in (CROSS, DIAG, ALL, CROSS[:2], CROSS[2:]):
                a, b = dirs[0]
                paint = y[i + a][j + b]
                yield (
                    "ray",
                    partial(
                        _draw,
                        dirs=dirs,
                        marker=None,
                        paint=None if paint == color else paint,
                        stop="block",
                    ),
                )
    shifts = {}
    for scene, target in scenes:
        _check(scene.end)
        if _size(scene.g) != _size(target):
            return
        before, after = {}, {}
        for p, c in scene.fg.items():
            before.setdefault(c, p)
        for i, row in enumerate(target):
            for j, c in enumerate(row):
                if c != scene.bg:
                    after.setdefault(c, (i, j))
        if before.keys() != after.keys():
            return
        for c, (i, j) in before.items():
            x, y = after[c]
            delta = x - i, y - j
            if shifts.setdefault(c, delta) != delta:
                return
    if shifts and any(d != (0, 0) for d in shifts.values()):
        if len(set(shifts.values())) == 1:
            yield (
                "translate",
                partial(_shift, shifts={None: next(iter(shifts.values()))}),
            )
        else:
            yield "translate_color", partial(_shift, shifts=shifts)


def _slide(s, direction, mover, target):
    a, b = direction
    out = [r[:] for r in s.g]
    # Process leading objects first so trailing objects stop against them.
    for group in sorted(s.mono, key=lambda t: -max(i * a + j * b for i, j in t)):
        _check(s.end)
        c = s.fg[group[0]]
        if mover is not None and c != mover:
            continue
        for i, j in group:
            out[i][j] = s.bg
        n = 0
        while True:
            stops = set()
            for i, j in group:
                x, y = i + (n + 1) * a, j + (n + 1) * b
                if not s.inside(x, y):
                    stops.add(None)
                elif out[x][y] != s.bg:
                    stops.add(out[x][y])
            if stops:
                if target is not None and target not in stops:
                    n = 0
                break
            n += 1
        for i, j in group:
            out[i + n * a][j + n * b] = c
    return out


def _draw(s, dirs, marker, paint, stop):
    out = [r[:] for r in s.g]
    for (i, j), c in s.fg.items():
        if marker is not None and marker != c:
            continue
        _check(s.end)
        for a, b in dirs:
            x, y = i + a, j + b
            path = []
            while s.inside(x, y):
                if (x, y) in s.fg:
                    if stop == "pair" and s.fg[x, y] == c:
                        for u, v in path:
                            out[u][v] = paint
                    if stop in ("block", "pair") or stop == s.fg[x, y]:
                        break
                elif stop == "pair":
                    path.append((x, y))
                else:
                    out[x][y] = c if paint is None else paint
                x, y = x + a, y + b
    return out


def _boxes(s, kind, paint=None):
    out = [r[:] for r in s.g]
    frames = []
    for group in [s.fg] if kind == "bbox" else s.mono:
        _check(s.end)
        if not group:
            return
        i, j, x, y = _bounds(group)
        c = s.fg[min(group)] if paint is None else paint
        if kind in ("frame", "interior"):
            if (
                x - i < 2
                or y - j < 2
                or len(group) != 2 * (x - i + y - j)
                or any(i < u < x and j < v < y for u, v in group)
            ):
                continue
            frames.append([r[j + 1 : y] for r in s.g[i + 1 : x]])
            for u in range(i + 1, x):
                for v in range(j + 1, y):
                    if out[u][v] == s.bg:
                        out[u][v] = c
        else:
            for u in range(i, x + 1):
                out[u][j] = out[u][y] = c
            for v in range(j, y + 1):
                out[i][v] = out[x][v] = c
    if kind == "interior":
        return frames[0] if len(frames) == 1 else None
    return out


def _vote(s, ph, pw):
    bins = {}
    for i, row in enumerate(s.g):
        for j, c in enumerate(row):
            counts = bins.setdefault((i % ph, j % pw), {})
            counts[c] = counts.get(c, 0) + 1
    tile = {}
    for p, counts in bins.items():
        best = max(counts, key=counts.get)
        if 2 * counts[best] <= sum(counts.values()):
            return
        tile[p] = best
    return [[tile[i % ph, j % pw] for j in range(s.w)] for i in range(s.h)]


def _local(s, kind, dirs, params=None):
    out = [r[:] for r in s.g]
    for i, row in enumerate(s.g):
        _check(s.end)
        for j, c in enumerate(row):
            if kind == "threshold":
                src, adj, k, dst = params
                if (
                    c == src
                    and sum(
                        s.inside(i + a, j + b) and s.g[i + a][j + b] == adj
                        for a, b in dirs
                    )
                    >= k
                ):
                    out[i][j] = dst
            elif kind == "erode":
                if c != s.bg and any((i + a, j + b) not in s.fg for a, b in dirs):
                    out[i][j] = s.bg
            elif c == s.bg:
                for a, b in dirs:
                    color = s.fg.get((i + a, j + b))
                    if color is not None and (
                        kind == "dilate" or color == s.fg.get((i - a, j - b))
                    ):
                        out[i][j] = color
                        break
    return out


def _signature(group):
    i, j, _, _ = _bounds(group)
    return frozenset((u - i, v - j) for u, v in group)


def _filter(s, prop, want, template=None):
    shapes = [_signature(t) for t in s.mono]
    counts = Counter(shapes)
    out = s.blank()
    for group, shape in zip(s.mono, shapes):
        _check(s.end)
        i, j, x, y = _bounds(group)
        if prop == "border":
            hit = i == 0 or j == 0 or x == s.h - 1 or y == s.w - 1
        elif prop == "hole":
            h, w = x - i + 1, y - j + 1
            hit = bool(holes(set(points(h, w)) - shape, h, w))
        elif prop == "symmetric":
            hit = all((x - i - u, v) in shape for u, v in shape) or all(
                (u, y - j - v) in shape for u, v in shape
            )
        elif prop == "template":
            hit = shape == template
        else:
            hit = counts[shape] == 1
        if hit == want:
            for u, v in group:
                out[u][v] = s.fg[u, v]
    return out


def _aggregate(s, order, kind, vertical):
    if not s.fg:
        return
    if kind == "palette":
        values = (
            sorted(set(s.fg.values()))
            if order == "color"
            else list(dict.fromkeys(s.fg.values()))
        )
    else:
        groups = sorted(
            s.mono,
            key={
                "row": min,
                "col": lambda t: min((j, i) for i, j in t),
                "area": len,
                "largest": lambda t: -len(t),
            }[order],
        )
        if kind == "stack":
            sizes = [_bounds(t) for t in groups]
            h = max(x - i + 1 for i, j, x, y in sizes)
            w = sum(y - j + 1 for i, j, x, y in sizes)
            if vertical:
                w = max(y - j + 1 for i, j, x, y in sizes)
                h = sum(x - i + 1 for i, j, x, y in sizes)
            if max(h, w) > 30:
                return
            out = [[s.bg] * w for _ in range(h)]
            offset = 0
            for t, (i, j, x, y) in zip(groups, sizes):
                for u, v in t:
                    out[u - i + offset * vertical][v - j + offset * (not vertical)] = (
                        s.fg[u, v]
                    )
                offset += x - i + 1 if vertical else y - j + 1
            return out
        values = [s.fg[t[0]] for t in groups]
        if kind == "areas":
            values = list(map(len, groups))
            if max(values) > 9:
                return
        elif kind == "counts":
            values = [c for c in sorted(set(values)) for _ in range(values.count(c))]
    return [[c] for c in values] if vertical else [values]


def _panel(s, n, m, kind, marker=None):
    h, w = (s.h + 1) // n - 1, (s.w + 1) // m - 1
    if min(h, w) < 1 or (s.h + 1) % n or (s.w + 1) % m:
        return
    if any(len(set(s.g[i])) != 1 for i in range(h, s.h, h + 1)) or any(
        len({row[j] for row in s.g}) != 1 for j in range(w, s.w, w + 1)
    ):
        return
    panels = [
        tuple(tuple(r[j : j + w]) for r in s.g[i : i + h])
        for i in range(0, s.h, h + 1)
        for j in range(0, s.w, w + 1)
    ]
    if kind == "odd":
        counts = Counter(panels)
        scores = [counts[p] == 1 for p in panels]
    elif kind == "marker":
        scores = [any(marker in r for r in p) for p in panels]
    else:
        scores = [sum(c != s.bg for r in p for c in r) for p in panels]
    best = (min if kind == "least" else max)(scores)
    if scores.count(best) == 1:
        return list(map(list, panels[scores.index(best)]))


def _first(s, op, arg):
    if op == "crop":
        return crop(s.g, s.fg) if s.fg else None
    if op == "gravity":
        vertical, reverse = arg
        rows = [
            sorted(row, key=lambda c: c != s.bg, reverse=reverse)
            for row in (zip(*s.g) if vertical else s.g)
        ]
        return list(map(list, zip(*rows))) if vertical else rows
    out = [r[:] for r in s.g]
    if op == "fill":
        for i, j in holes(set(points(s.h, s.w)) - s.fg.keys(), s.h, s.w):
            out[i][j] = arg
    else:
        for i, j in s.fg:
            if not any((i + a, j + b) in s.fg for a, b in arg):
                out[i][j] = s.bg
    return out


def _second(g, bg, op, arg):
    if not g:
        return
    if op == "d4":
        if arg >= 4:
            g = [r[::-1] for r in g]
        for _ in range(arg % 4):
            g = list(map(list, zip(*g[::-1])))
        return g
    if op == "map":
        if any(c not in arg for row in g for c in row):
            return
        return [[arg[c] for c in row] for row in g]
    if op == "upscale":
        if max(_size(g)) * arg <= 30:
            return [
                [c for c in row for _ in range(arg)] for row in g for _ in range(arg)
            ]
        return
    h, w = _size(g)
    out = [r[:] for r in g]
    for i, j in points(h, w):
        if g[i][j] != bg:
            for a, b in CROSS:
                x, y = i + a, j + b
                if 0 <= x < h and 0 <= y < w and g[x][y] == bg:
                    out[x][y] = arg
    return out


def _compose(s, first, second):
    return _second(_first(s, *first), s.bg, *second)


def _compositions(scenes, colors):
    starts = [("crop", None), ("denoise", CROSS), ("denoise", ALL)]
    starts.extend(("gravity", (v, bool(r))) for v, r in points(2, 2))
    starts.extend(("fill", c) for c in colors)
    for first in starts:
        examples = []
        for s, t in scenes:
            _check(s.end)
            g = _first(s, *first)
            if not g:
                break
            examples.append((g, t))
        else:
            g, t = examples[0]
            h, w = _size(g)
            H, W = _size(t)
            seconds = []
            if (H, W) in ((h, w), (w, h)):
                seconds.extend(("d4", i) for i in range(1, 8))
            if H % h == W % w == 0 and H // h == W // w > 1:
                seconds.append(("upscale", H // h))
            if (H, W) == (h, w):
                table = {}
                for src, dst in examples:
                    for row, line in zip(src, dst):
                        for c, d in zip(row, line):
                            table.setdefault(c, d)
                seconds.append(("map", table))
                seconds.extend(("outline", c) for c in colors)
            for second in seconds:
                _check(s.end)
                if _second(g, s.bg, *second) == t:
                    yield (
                        first[0] + "_" + second[0],
                        partial(_compose, first=first, second=second),
                    )


def _rules(scenes):
    s, t = scenes[0]
    h, w = s.h, s.w
    H, W = _size(t)
    colors = sorted({c for _, y in scenes for row in y for c in row})
    if (h + 1) % (H + 1) == (w + 1) % (W + 1) == 0 and (h, w) != (H, W):
        n, m = (h + 1) // (H + 1), (w + 1) // (W + 1)
        for kind in ("odd", "most", "least", "marker"):
            for marker in colors if kind == "marker" else [None]:
                yield (
                    "panel_" + kind,
                    partial(_panel, n=n, m=m, kind=kind, marker=marker),
                )
    if H < h and W < w:
        yield "interior", partial(_boxes, kind="interior")
    for vertical in (False, True):
        for kind in ("palette", "objects", "counts", "areas", "stack"):
            if kind != "stack" and (W if vertical else H) != 1:
                continue
            orders = (
                ("row", "color")
                if kind == "palette"
                else ("row", "col", "area", "largest")
            )
            for order in orders:
                yield (
                    kind,
                    partial(_aggregate, order=order, kind=kind, vertical=vertical),
                )
    if all(_size(x.g) == _size(y) for x, y in scenes):
        yield from _same(scenes)
    yield from _compositions(scenes, colors)


def _same(scenes):
    s, t = scenes[0]
    changes = {
        (a, b)
        for x, y in scenes
        for r, line in zip(x.g, y)
        for a, b in zip(r, line)
        if a != b
    }
    if not changes:
        return
    paints = sorted({b for a, b in changes})
    sources = {a for a, b in changes}
    for kind in ("frame", "component_box", "bbox"):
        for paint in [None, *paints]:
            yield kind, partial(_boxes, kind=kind, paint=paint)
    if sources == {s.bg}:
        for kind in ("gap", "dilate"):
            for dirs in (CROSS, ALL, DIAG):
                yield kind, partial(_local, kind=kind, dirs=dirs)
    if len(changes) == 1:
        src, dst = next(iter(changes))
        # Only colors adjacent to a changed cell can satisfy a positive threshold.
        x, i, j = next(
            (x, i, j)
            for x, y in scenes
            for i, j in points(x.h, x.w)
            if x.g[i][j] != y[i][j]
        )
        for dirs in (CROSS, ALL):
            counts = Counter(
                x.g[i + a][j + b] for a, b in dirs if x.inside(i + a, j + b)
            )
            for adj, count in counts.items():
                for k in range(1, count + 1):
                    yield (
                        "threshold",
                        partial(
                            _local,
                            kind="threshold",
                            dirs=dirs,
                            params=(src, adj, k, dst),
                        ),
                    )
    # A completed grid must repeat exactly, even when the input has corrupt cells.
    h, w = _size(t)
    for ph in range(1, h + 1):
        if t[ph:] != t[:-ph]:
            continue
        for pw in range(1, w + 1):
            if ph * pw * 2 <= h * w and all(r[pw:] == r[:-pw] for r in t):
                yield "vote", partial(_vote, ph=ph, pw=pw)

    if sources == {s.bg}:
        for dirs in (CROSS, DIAG, ALL, *[(d,) for d in ALL], CROSS[:2], CROSS[2:]):
            for marker in [None, *sorted(set(s.fg.values()))]:
                for stop in ("block", "edge", "pair"):
                    for paint in [None] + paints if stop != "pair" else paints:
                        yield (
                            {"pair": "link", "edge": "extend", "block": "ray"}[stop],
                            partial(
                                _draw, dirs=dirs, marker=marker, paint=paint, stop=stop
                            ),
                        )
        # A designated wall stops the ray while other colors remain intact.
        palette = sorted(set(s.fg.values()))
        if len(palette) >= 3:
            for marker in palette:
                for wall in palette:
                    if wall != marker:
                        for d in ALL:
                            yield (
                                "wall_ray",
                                partial(
                                    _draw,
                                    dirs=(d,),
                                    marker=marker,
                                    paint=None,
                                    stop=wall,
                                ),
                            )
    if paints == [s.bg]:
        for dirs in (CROSS, ALL):
            yield "erode", partial(_local, kind="erode", dirs=dirs)
        for prop in ("border", "unique", "symmetric", "hole"):
            for want in (True, False):
                yield "keep_" + prop, partial(_filter, prop=prop, want=want)
        for shape in dict.fromkeys(_signature(group) for group in s.mono):
            yield (
                "template",
                partial(_filter, prop="template", want=True, template=shape),
            )
    if all(
        Counter(c for row in x.g for c in row) == Counter(c for row in y for c in row)
        for x, y in scenes
    ):
        for direction in ALL:
            for mover in [None, *sorted(sources - {s.bg})]:
                for target in [None, *sorted(set(s.fg.values()) - {mover})]:
                    yield (
                        "slide",
                        partial(
                            _slide, direction=direction, mover=mover, target=target
                        ),
                    )
