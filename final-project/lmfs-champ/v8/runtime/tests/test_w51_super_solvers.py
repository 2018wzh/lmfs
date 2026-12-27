import asyncio
import functools
import operator
from time import monotonic

import pytest

from harness import arc_turbo as arc
from harness import code_codet, math_fusion


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for key in ("DEFAULT", "ARC_DSL_TURBO", "MATH_SELF_REPAIR", "CODE_SELF_DEBUG"):
        monkeypatch.setenv("V9_" + key, "1")


def grid(s):
    return [list(map(int, r)) for r in s.split()]


CASES = [
    ("crop", "0000 0120 0000", "12"),
    ("largest", "1102 1000", "11 10"),
    ("smallest", "1102 1000", "2"),
    ("most_colors", "120333", "12"),
    ("unique_color", "101022", "22"),
    ("hollow", "11102 10100 11100", "111 101 111"),
    ("holes", "111 101 111", "111 171 111"),
    ("outline", "000 020 000", "070 727 070"),
    ("rank", "1103", "2207"),
    ("count", "1103", "2207"),
    ("neighbor", "12013", "47057"),
    ("stamp", "12000 00090", "12000 00012"),
    ("scale", "12", "1122 1122"),
    ("mode", "1122 1023", "12"),
    ("tile", "12", "1212 1212"),
    ("checker", "12", "1200 0012"),
    ("periodic_size", "12", "12121"),
    ("gravity", "10203", "00123"),
    ("gravity", "10203", "12300"),
    ("gravity", "1 0 2 0 3", "0 0 1 2 3"),
    ("gravity", "1 0 2 0 3", "1 2 3 0 0"),
    ("gravity", "1008200", "0018002"),
    ("connect", "1001", "1111"),
    ("connect", "1 0 1", "1 1 1"),
    ("connect", "100 000 001", "100 010 001"),
    ("connect", "001 000 100", "001 010 100"),
    ("xor", "110090110", "1010"),
    ("and", "110090110", "0100"),
    ("or", "110090110", "1110"),
    ("nor", "110090110", "0001"),
    ("diff", "110090110", "1000"),
    ("majority", "110 999 011 999 010", "010"),
    ("overlay", "1209034", "124"),
    ("overlay", "10902 99999 30904", "12"),
    ("or", "1000901009001090001", "1111"),
]


@pytest.mark.parametrize("name,x,y", CASES)
def test_rules(name, x, y):
    x, y = grid(x), grid(y)
    expected = (len(y), len(y[0]))
    assert any(
        key[0] == name and out == y
        for key, out in arc.programs(
            x,
            0,
            set(functools.reduce(operator.iadd, y, [])),
            expected,
            y,
            {},
            monotonic() + 1,
        )
    )
    check(x, y)


def check(x, y):
    start = monotonic()
    res = arc.solve_arc_cpu([(x, y), (x, y)], x)
    assert res and res["output"] == y
    assert monotonic() - start < 0.05
    bad = [r[:] for r in y]
    bad[-1][-1] = (bad[-1][-1] + 1) % 10
    assert arc.solve_arc_cpu([(x, y), (x, bad)], x) is None


@pytest.mark.parametrize(
    "name,x,y",
    [
        ("horizontal", "99 34 12", "12 34 12"),
        ("vertical", "129 349", "121 343"),
        ("diagonal", "193 245 356", "123 245 356"),
        ("anti", "123 452 791", "123 452 741"),
        ("180", "993 656 321", "123 656 321"),
        ("90", "191 343 131", "131 343 131"),
        ("periodic", "1292 3494 9999 3494", "1212 3434 1212 3434"),
    ],
)
def test_inpaint(name, x, y):
    x, y = grid(x), grid(y)
    assert any(
        name in key and out == y for key, out in arc.inpaint(x, [9], monotonic() + 1)
    )
    check(x, y)


def test_unseen():
    assert arc.solve_arc_cpu(
        [([[1, 0, 1]], [[1, 1, 1]]), ([[2, 0, 2]], [[2, 2, 2]])], [[4, 0, 0, 4]]
    )["output"] == [[4] * 4]
    assert not arc.solve_arc_cpu([([[1]], [[2]])], [[1]], 0)


@pytest.mark.parametrize(
    "mode,budget,adopt",
    [
        ("conflict", 4, True),
        ("error", 4, True),
        ("raised", 4, True),
        ("novel", 4, False),
        ("conflict", 1, False),
        ("agree", 4, False),
        ("off", 4, False),
        ("bad", 4, False),
    ],
)
def test_math(mode, budget, adopt, monkeypatch):
    if mode == "off":
        monkeypatch.setenv("V9_DEFAULT", "0")
    calls = []

    async def gen(specs):
        calls.append(specs)
        if len(calls) == 1:
            return (
                ["result=1/0"]
                if mode in ("error", "raised")
                else ["result=2", "result=1+1" if mode == "agree" else "result=3"]
            )
        return [{"novel": "result=7", "bad": "result=1/0"}.get(mode, "result=4//2")]

    async def calc(code, timeout):
        if "1/0" in code:
            if mode == "raised":
                raise ZeroDivisionError()
            return {"error": "ZeroDivisionError"}
        return {"value": {"result=3": 3, "result=7": 7}.get(code, 2)}

    res = asyncio.run(
        math_fusion.run_math_multi_calc(
            "solve", None, "", False, gen, calc, budget_s=budget
        )
    )
    assert (res["source"] == "math_self_repair") == adopt
    assert len(calls) == (1 if mode in ("off", "agree") or budget < 2 else 2)
    if len(calls) > 1:
        assert (
            "ZeroDivisionError" if mode in ("error", "raised") else "Candidate values"
        ) in calls[1][0]["prompt"]
    if adopt:
        assert float(res["chosen"]) == 2


@pytest.mark.parametrize(
    "mode",
    [
        "public",
        "generated",
        "exception",
        "crash",
        "equal",
        "low",
        "off",
        "single",
        "pass",
    ],
)
def test_code(mode, monkeypatch):
    if mode == "off":
        monkeypatch.setenv("V9_DEFAULT", "0")
    calls = []
    line = "assert f(2) == 2"

    async def gen(specs):
        calls.append(specs)
        if len(calls) > 1:
            return ["def f(x):\n    return x"]
        return [
            "def f(x):\n    return 0"
            if s["tag"].startswith("C")
            else line
            if mode != "single" or s["tag"] == "T0"
            else ""
            for s in specs
        ]

    async def verify(codes, tests, **kw):
        new = len(calls) > 1
        ok = mode == "pass" or new and mode not in ("equal", "crash")
        return [
            {
                "results": [
                    {
                        "passed": ok,
                        "actual": "0",
                        "expected": "2",
                        "error": ""
                        if ok
                        else "ValueError"
                        if mode in ("exception", "crash")
                        else "AssertionError",
                    }
                    for t in tests
                ]
            }
            for c in codes
        ]

    result = asyncio.run(
        code_codet.run_codet(
            "def f(x):",
            [] if mode in ("single", "generated") else [line],
            gen,
            verify,
            budget_s=3 if mode == "low" else 10,
        )
    )
    if mode == "off":
        assert calls[-1][0]["tag"] == "REPAIR"
        return
    assert result.repaired == (mode in ("public", "generated", "exception"))
    assert len(calls) == (1 if mode in ("pass", "low", "single") else 2)
    if len(calls) > 1:
        prompt = calls[-1][0]["prompt"]
        assert line in prompt and "actual=0" in prompt and "return 0" in prompt


def test_off(monkeypatch):
    monkeypatch.setenv("V9_DEFAULT", "0")
    assert arc.solve_arc_cpu([([[1]], [[1, 1]])], [[2]]) is None


@pytest.mark.parametrize(
    "x,y,test,expected",
    [
        ("0120", "21", "03450", "543"),
        ("0120", "1 2", "03450", "3 4 5"),
        ("1103", "2207", "440555", "770222"),
        ("110090110", "1010", "001190101", "0110"),
        ("12000 00090", "12000 00012", "34000 00900", "34000 00340"),
        ("111 101 111", "111 171 111", "2222 2002 2222", "2222 2772 2222"),
        ("129 349", "121 343", "569 789", "565 787"),
        ("12", "1122 1122", "45", "4455 4455"),
    ],
)
def test_transfer(x, y, test, expected):
    res = arc.solve_arc_cpu([(grid(x), grid(y))], grid(test))
    assert res and res["output"] == grid(expected)


def test_search_integration():
    from types import SimpleNamespace

    from harness.arc_search import ArcProgramSearch

    engine = ArcProgramSearch(enable_cpu_solver=True)
    session = SimpleNamespace(safe_remaining_ms=lambda: 5000)
    result = asyncio.run(
        engine.search_programs(session, [(grid("0120"), grid("21"))], grid("0450"))
    )
    assert result.meta["rule"] == "turbo_crop_mirror"
    assert result.meta["output"] == grid("54")


@pytest.mark.parametrize("value,accepted", [("1/2", True), ("0.50000001", False)])
def test_rational(value, accepted):
    async def gen(specs):
        return ["result=1/2", "result=3"] if len(specs) > 1 else ["result=2/4"]

    async def calc(code, timeout):
        return {"value": {"result=1/2": "0.5", "result=3": "3"}.get(code, value)}

    res = asyncio.run(
        math_fusion.run_math_multi_calc("solve", None, "", False, gen, calc)
    )
    assert (res["source"] == "math_self_repair") == accepted


@pytest.mark.parametrize("error", ["ValueError", "TimeoutError"])
def test_debug_partial_crash(error):
    async def gen(specs):
        if len(specs) == 1:
            return ["def f(x):\n    return x"]
        return [
            "def f(x):\n    return 0" if s["tag"].startswith("C") else "" for s in specs
        ]

    async def verify(codes, tests, **kw):
        return [
            {
                "results": [
                    {"passed": "return x" in c},
                    {"passed": False, "error": error},
                ]
            }
            for c in codes
        ]

    result = asyncio.run(
        code_codet.run_codet(
            "def f(x):",
            ["assert f(1) == 1", "assert f(2) == 2"],
            gen,
            verify,
            budget_s=10,
        )
    )
    assert not result.repaired
