"""Synthetic, in-memory checks for the bounded CPU solver."""

from random import Random
from statistics import median
from time import monotonic, perf_counter

import pytest

from harness import arc_turbo as arc


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_ARC_DSL_TURBO", "1")


def grid(text):
    return [list(map(int, row)) for row in text.split()]


CASES = [
    ("translate", "01200", "00120"),
    ("translate_color", "10002", "01020"),
    ("slide", "10002 01000", "00012 00001"),
    ("ray", "1002 0000", "1112 0000"),
    ("extend", "10020", "11121"),
    ("link", "1001 0000", "1771 0000"),
    ("frame", "11102 10100 11100", "11102 17100 11100"),
    ("interior", "1111 1201 1111", "20"),
    ("bbox", "100 000 002", "777 707 777"),
    ("component_box", "11022 10020", "11022 11022"),
    ("mirror_x", "12 34", "1221 3443"),
    ("mirror_y", "12 34", "12 34 34 12"),
    ("kaleidoscope", "12 34", "1221 3443 3443 1221"),
    ("halfturn_concat", "12 34", "1243 3421"),
    ("unit", "1212 3434 1212 3434", "12 34"),
    ("vote", "1292 3434 1212 3484", "1212 3434 1212 3434"),
    ("threshold", "212 010 010", "272 010 010"),
    ("gap", "10100 00002 00000 00002", "11100 00002 00002 00002"),
    ("dilate", "000 020 000", "222 222 222"),
    ("erode", "111 111 111", "000 010 000"),
    ("stack", "11003 10003 00003", "113 103 003"),
    ("palette", "30103", "31"),
    ("objects", "30103", "3 1 3"),
    ("areas", "33011 30000", "32"),
    ("counts", "30103", "133"),
    ("keep_border", "1000 0020 0000", "1000 0000 0000"),
    ("keep_hole", "11102 10100 11100", "11100 10100 11100"),
    ("keep_symmetric", "11033 10000", "00033 00000"),
    ("keep_unique", "110203 000000", "110000 000000"),
    ("template", "110203 000000", "000203 000000"),
    ("panel_odd", "10920910", "20"),
    ("panel_most", "10922930", "22"),
    ("panel_least", "11920933", "20"),
    ("panel_marker", "10920930", "20"),
]


@pytest.mark.parametrize("name,x,y", CASES)
def test_family(name, x, y):
    x, y = grid(x), grid(y)
    scenes = [(arc._Scene(x, 0, monotonic() + 1), y)]
    assert any(
        key == name and op(scenes[0][0]) == y
        for generate in (arc._fast, arc._rules)
        for key, op in generate(scenes)
    )
    assert arc.solve_arc_cpu([(x, y)], x)["output"] == y


@pytest.mark.parametrize("name,x,y", CASES)
def test_conflict(name, x, y):
    x, y = grid(x), grid(y)
    bad = [r[:] for r in y]
    bad[-1][-1] = (bad[-1][-1] + 1) % 10
    assert arc.solve_arc_cpu([(x, y), (x, bad)], x) is None


@pytest.mark.parametrize("flag", ["V9_DEFAULT", "V9_ARC_DSL_TURBO"])
@pytest.mark.parametrize("value", [None, "0"])
def test_gate(monkeypatch, flag, value):
    if value is None:
        monkeypatch.delenv(flag)
    else:
        monkeypatch.setenv(flag, value)
    assert arc.solve_arc_cpu([(grid("12"), grid("1221"))], grid("34")) is None


def dot(n, i, j, c):
    g = [[0] * n for _ in range(n)]
    g[i][j] = c
    return g


@pytest.mark.parametrize("a,b", arc.ALL)
@pytest.mark.parametrize("c", range(1, 10))
@pytest.mark.parametrize("distance", [1, 2])
def test_translate_transfer(a, b, c, distance):
    def pair(n, i, j, color):
        return dot(n, i, j, color), dot(n, i + a * distance, j + b * distance, color)

    x, y = pair(9, 4, 4, c % 9 + 1)
    result = arc.solve_arc_cpu([pair(7, 2, 3, c), pair(8, 4, 5, c)], x)
    assert result["output"] == y


@pytest.mark.parametrize("a,b", arc.ALL)
@pytest.mark.parametrize("c", range(1, 10))
def test_ray_transfer(a, b, c):
    def pair(n, i, j):
        x = dot(n, i, j, c)
        y = dot(n, i, j, c)
        while 0 <= i < n and 0 <= j < n:
            y[i][j] = c
            i += a
            j += b
        return x, y

    x, y = pair(8, 3, 4)
    assert arc.solve_arc_cpu([pair(5, 2, 2), pair(6, 3, 2)], x)["output"] == y


@pytest.mark.parametrize(
    "axis", ["horizontal", "vertical", "both", "rotate_right", "rotate_down"]
)
@pytest.mark.parametrize("h,w", [(1, 3), (2, 3), (3, 2), (4, 5), (5, 4), (6, 6)])
def test_expand_transfer(axis, h, w):
    def pair(n, m):
        x = [[(i * m + j) % 9 + 1 for j in range(m)] for i in range(n)]
        y = [r + r[::-1] for r in x] if axis in ("horizontal", "both") else x
        if axis in ("vertical", "both"):
            y = y + y[::-1]
        if axis == "rotate_right":
            y = [r + t[::-1] for r, t in zip(x, x[::-1])]
        if axis == "rotate_down":
            y = x + [r[::-1] for r in x[::-1]]
        return x, y

    x, y = pair(h, w)
    assert arc.solve_arc_cpu([pair(2, 3), pair(3, 4)], x)["output"] == y


@pytest.mark.parametrize(
    "first,x,mid",
    [
        ("gravity", "1000 0020 0000", "0000 0000 1020"),
        ("fill", "00000 01110 01010 01110 00000", "00000 01110 01710 01110 00000"),
        ("crop", "00000 01200 01000 00000", "12 10"),
        ("denoise", "11000 10002 00000", "11000 10000 00000"),
    ],
)
@pytest.mark.parametrize("second", ["d4", "map", "upscale", "outline"])
def test_two_steps(first, x, mid, second):
    x, mid = grid(x), grid(mid)
    if second == "d4":
        y = [list(row) for row in zip(*mid[::-1])]
    elif second == "map":
        y = [[9 - c for c in r] for r in mid]
    elif second == "upscale":
        y = [[v for c in r for v in (c, c)] for r in mid for _ in range(2)]
    else:
        y = [r[:] for r in mid]
        for i, r in enumerate(mid):
            for j, c in enumerate(r):
                if c == 0 and any(
                    0 <= u < len(mid) and 0 <= v < len(r) and mid[u][v]
                    for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                ):
                    y[i][j] = 8
    scene = arc._Scene(x, 0, monotonic() + 1)
    assert any(
        key == first + "_" + second and op(scene) == y
        for key, op in arc._rules([(scene, y)])
    )
    assert arc.solve_arc_cpu([(x, y)], x)["output"] == y


@pytest.mark.parametrize("a,b", arc.ALL)
@pytest.mark.parametrize("distance", [1, 2, 3, 4])
def test_incompatible_distinct_inputs(a, b, distance):
    # A second example introduces an impossible size and a new color.
    x = dot(11, 5, 5, 2)
    y = dot(11, 5 + a * distance, 5 + b * distance, 2)
    assert (
        arc.solve_arc_cpu(
            [(x, y), (dot(11, 5, 5, 3), [[7] * 13 for _ in range(13)])], x
        )
        is None
    )


@pytest.mark.parametrize("a,b", arc.ALL)
@pytest.mark.parametrize("paint", [1, 4, 7, 9])
def test_ray_paint(a, b, paint):
    def pair(n):
        k = n // 2
        x = dot(n, k, k, 2)
        y = dot(n, k, k, 2)
        for step in range(1, k + 1):
            y[k + step * a][k + step * b] = paint
        return x, y

    x, y = pair(9)
    assert arc.solve_arc_cpu([pair(5), pair(7)], x)["output"] == y


@pytest.mark.parametrize(
    "x,y,q,want",
    [
        ("10002 01000", "00012 00001", "100002 010000", "000012 000001"),
        ("10002 01002", "00012 00012", "100002 010002", "000012 000012"),
        ("10002", "01020", "0100020", "0010200"),
        ("1001", "1771", "30003", "37773"),
        ("10920910", "20", "30940930", "40"),
        ("1111 1201 1111", "20", "33333 34563 33333", "456"),
        ("000 010 000", "010 111 010", "0000 0020 0000", "0020 2222 0020"),
        ("0120 0000", "1122 1122", "03450 00000", "334455 334455"),
    ],
)
def test_transfer(x, y, q, want):
    examples = [(x, y)]
    # A second example distinguishes sliding from a fixed shift, linking
    # from an outline, panel selection from XOR, and scaling from dilation.
    extra = {
        "10002 01000": ("01002 00010", "00012 00001"),
        "1001": ("0200020", "0277720"),
        "10920910": ("50960950", "60"),
        "0120 0000": ("00000 05600 00000", "5566 5566"),
    }
    if x in extra:
        examples.append(extra[x])
    result = arc.solve_arc_cpu([(grid(a), grid(b)) for a, b in examples], grid(q))
    assert result and result["output"] == grid(want)


@pytest.mark.parametrize("n", [7, 30])
def test_latency(n):
    rng = Random(56)
    times = []
    for i in range(32):
        a, b = arc.ALL[i % 8]

        def example(a=a, b=b, mode=i // 8):
            u, v = rng.randrange(1, n - 1), rng.randrange(1, n - 1)
            color = rng.randrange(1, 10)
            x = dot(n, u, v, color)
            if mode == 0:
                return x, dot(n, u + a, v + b, color)
            if mode == 1:
                ph, pw = (2, 3) if n % 6 == 0 else (1, n)
                tile = [[(color + r + j) % 10 for j in range(pw)] for r in range(ph)]
                return [
                    [tile[r % ph][j % pw] for j in range(n)] for r in range(n)
                ], tile
            y = [row[:] for row in x]
            for dr, dc in arc.CROSS if mode == 2 else [(a, b)]:
                r, c = u + dr, v + dc
                while 0 <= r < n and 0 <= c < n:
                    y[r][c] = color
                    r, c = r + dr, c + dc
            return x, y

        pairs = [example(), example()]
        x, y = example()
        start = perf_counter()
        result = arc.solve_arc_cpu(pairs, x)
        times.append((perf_counter() - start) * 1000)
        assert result and result["output"] == y

    for mode in ("checker", "frame", "holes", "erode"):

        def dense(c, mode=mode):
            x, y = [], []
            for i in range(n):
                src, dst = [], []
                for j in range(n):
                    distance = min(i, j, n - 1 - i, n - 1 - j)
                    if mode == "frame":
                        src.append(c if distance == 0 else 0)
                        dst.append(c if distance == 0 else 7)
                    elif mode == "erode":
                        src.append(c if distance else 0)
                        dst.append(c if distance > 1 else 0)
                    else:
                        src.append(c if (i + j) % 2 else 0)
                        dst.append(
                            (7 if src[-1] else 0)
                            if mode == "checker"
                            else (src[-1] or (7 if distance else 0))
                        )
                x.append(src)
                y.append(dst)
            return x, y

        pairs = [dense(1), dense(2)]
        x, y = dense(3)
        start = perf_counter()
        result = arc.solve_arc_cpu(pairs, x)
        times.append((perf_counter() - start) * 1000)
        assert result and result["output"] == y

    def noise():
        return [[rng.randrange(10) for _ in range(n)] for _ in range(n)]

    for _ in range(5):
        pairs = [(noise(), noise()), (noise(), noise())]
        x = noise()
        start = perf_counter()
        assert arc.solve_arc_cpu(pairs, x) is None
        times.append((perf_counter() - start) * 1000)
    print(f"size={n} median={median(times):.4f} max={max(times):.4f} ms")
    assert median(times) < 2 and max(times) < 160


def test_specific_obstacle():
    pairs = [(grid("1020300"), grid("1121300")), (grid("1002030"), grid("1112130"))]
    assert arc.solve_arc_cpu(pairs, grid("10200300"))["output"] == grid("11211300")


def test_cooperative_timeout(monkeypatch):
    ticks = iter(i / 1000 for i in range(1000))
    monkeypatch.setattr(arc, "monotonic", lambda: next(ticks))
    assert arc.solve_arc_cpu([(grid("10"), grid("01"))], grid("20"), 5) is None
