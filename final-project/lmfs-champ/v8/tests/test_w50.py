import asyncio
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from harness import v9, arc_search as arc, cast_ensemble as cast, code_codet, math_fusion
from serving import backend


@pytest.mark.parametrize("flag", ["CAST_CROSS_ENS", "ARC_CROSS_BUDGET", "MATH_HIGH_BUDGET", "CODE_HIGH_BUDGET"])
def test_gate(monkeypatch, flag):
    monkeypatch.setenv("V9_" + flag, "1")
    monkeypatch.setenv("V9_DEFAULT", "0")
    assert not v9.trial(flag)
    monkeypatch.setenv("V9_DEFAULT", "1")
    assert v9.trial(flag)
    monkeypatch.delenv("V9_" + flag)
    assert not v9.trial(flag)


def test_mixture():
    names = list("ABCDEFGHI")
    def expert(i, n=3):
        return cast.combine_cast_orders(names, [{k: float(i == k) for k in names}] * n)
    a = expert("A")
    result = v9.cast_mix(names, a, expert("I"), ())
    assert result.probs["A"] == pytest.approx(.55)
    assert result.probs["I"] == pytest.approx(.45)
    assert v9.cast_mix(names, a, expert("I", 2), ()) is a
    assert v9.cast_mix(names, a, expert("I"), ["A"]).best_name == "I"


def test_interleaved(monkeypatch):
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_ARC_CROSS_BUDGET", "1")
    grid = [[1, 2, 3], [4, 5, 6]]
    routes = Counter()

    async def echo(req):
        await asyncio.sleep(0)
        routes[backend._expert.get()] += 1
        return NS(text=req.prompt.split("--Test Input--\n")[1].split("\n仅")[0])

    session = NS(max_inflight=4, safe_remaining_ms=lambda: 3000,
                 is_current=lambda gen: True, call_generate=echo)
    votes, _, _ = asyncio.run(arc.ArcProgramSearch()._batch_views(session, [(grid, grid)], grid, 1))
    assert votes == {arc.pp.grid_to_official_json(grid): 16}
    assert routes == {"B": 8, "arc-v9": 8}
    assert backend._expert.get() is None


def test_changed_shape():
    votes = Counter({"[[2]]": 2, "[[1,2]]": 2})
    assert arc.shape_votes([([[1]], [[1, 2]])], [[2]], votes).most_common(1) == [("[[1,2]]", 2.5)]


@pytest.mark.parametrize("image,values,expected", [
    ("photo", "111222", "1"), (None, "11122222", "1"),
    (None, "12122222", "2"), (None, "12121212", "")])
def test_math(monkeypatch, image, values, expected):
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_MATH_HIGH_BUDGET", "1")
    async def generate(specs):
        assert len(specs) == len(values)
        assert {s["temperature"] for s in specs} == {0., .25, .45, .65}
        return [f"result = {v} + {i} - {i}" for i, v in enumerate(values)]
    async def sandbox(code, timeout):
        return {"value": code.split()[2]}
    result = asyncio.run(math_fusion.run_math_multi_calc("Find x", image, "4", True, generate, sandbox, budget_s=9))
    assert result["chosen"] == expected


def test_eight_codes(monkeypatch):
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_CODE_HIGH_BUDGET", "1")
    calls = []
    async def generate(specs):
        calls.extend(specs)
        return [None] * len(specs)
    asyncio.run(code_codet.run_codet("def f(x):", [], generate, None))
    assert [s["tag"] for s in calls[:8]] == [f"C{i}" for i in range(8)]
    assert len({s["temperature"] for s in calls[:8]}) == 8


@pytest.mark.parametrize("passed", [True, False])
def test_self_debug(monkeypatch, passed):
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_CODE_HIGH_BUDGET", "1")
    calls = []
    async def generate(specs):
        calls.append(specs)
        if len(calls) == 2:
            assert len(specs) == 1 and specs[0]["tag"] == "REPAIR"
            assert "return 0" in specs[0]["prompt"]
            return ["def f(x):\n    return x"]
        return ["def f(x):\n    return 0" if s["tag"].startswith("C")
                else "assert f(2) == 2" for s in specs]
    async def verify(codes, tests, **kwargs):
        assert tests
        return [dict(results=[dict(passed=passed and "return x" in c) for _ in tests]) for c in codes]
    result = asyncio.run(code_codet.run_codet("def f(x):", [], generate, verify))
    assert len(calls) == 2
    assert result.repaired is passed


@pytest.mark.parametrize("left,expected", [(10000, 7), (1500, 1.5), (-10, 0)])
def test_budget(monkeypatch, left, expected):
    monkeypatch.setattr(v9.time, "monotonic", lambda: 12.)
    assert v9.remaining(NS(created_at=10., safe_remaining_ms=lambda: left), 9.) == expected


def test_math_preserves_partial_batch(monkeypatch):
    from harness.solvers import MathSolver
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_MATH_HIGH_BUDGET", "1")
    async def generate(reqs, timeout_s):
        assert 0 < timeout_s <= 8
        return [NS(text=f"result = {i} - {i} + 7") for i in range(3)] + [None] * 5
    session = NS(state={"prompt": "Find x"}, generation_id=1, numeric_first=None,
                 safe_remaining_ms=lambda: 9700, is_current=lambda gen: True,
                 call_generate_many=generate)
    sandbox = NS(eval_math_calc=lambda code, timeout: {"status":"done", "result":7})
    chosen = asyncio.run(MathSolver(sandbox=sandbox).verify(session))
    assert chosen.answer == "7"
