import asyncio
import json
import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from harness import sandbox, v10
from harness.arc_search import ArcProgramSearch
from harness.code_codet import run_codet
from harness.solvers import MathSolver
from harness.session import QuestionSession


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for name in ("DEFAULT", "ARC_PURE_PROGRAM", "ARC_PROG_REPAIR", "ARC_DEEP_TTA",
                 "MATH_CLEAN", "MATH_DEEP_CALC", "CODE_DEEP_DEBUG"):
        monkeypatch.setenv("V10_" + name, "1")
    monkeypatch.setenv("V9_DEFAULT", "0")


def session(ms=9000):
    return NS(state={"prompt": "Q"}, own_answer_turn=True, opponent_active=False,
              generation_id=1, is_current=lambda g: g == 1, safe_remaining_ms=lambda: ms,
              solver=NS(sandbox=sandbox), max_inflight=6, best_candidate=lambda: None,
              numeric_first=None, is_excluded=lambda x: False, call_generate=AsyncMock())


@pytest.mark.parametrize("flag,kind", [
    ("ARC_PROG_REPAIR", "arc"), ("ARC_DEEP_TTA", "arc"),
    ("MATH_DEEP_CALC", "math"), ("CODE_DEEP_DEBUG", "code")])
def test_switches(monkeypatch, flag, kind):
    if kind == "arc":
        monkeypatch.setenv("V10_" + ("ARC_DEEP_TTA" if flag.endswith("REPAIR") else "ARC_PROG_REPAIR"), "0")
    assert v10.deepen(kind)
    monkeypatch.setenv("V10_" + flag, "0")
    assert not v10.deepen(kind)
    monkeypatch.setenv("V10_" + flag, "1")
    monkeypatch.setenv("V10_DEFAULT", "0")
    assert not v10.deepen(kind)


def test_preview_and_turn():
    async def run():
        solver = NS(fast=AsyncMock(return_value=None), verify=AsyncMock(return_value=None))
        s = QuestionSession("q", "math", NS(), solver=solver, deadline_s=time.monotonic()+10)
        await s.start_preview()
        await s._tasks["fast"][1]
        solver.verify.assert_not_awaited()
        async def verify(active):
            assert v10.active(active)
        solver.verify.side_effect = verify
        await s.on_event("my_turn", {"remaining": 8})
        solver.verify.assert_awaited_once()
        assert not v10.active(s)
    asyncio.run(run())


@pytest.mark.parametrize("ms,body,ok", [(3199, "grid", False), (3200, "grid", True),
                                       (5000, "[[0]]", False),
                                       (5000, "grid if grid != [[3]] else [[1],[]]", False)])
def test_arc_repair(ms, body, ok):
    s = session(ms)
    s.call_generate.side_effect = [NS(text="def transform(grid): return "+b)
                                   for b in ("[[0]]", "[[1]]", "1/0", body)]
    candidate = asyncio.run(ArcProgramSearch().search_programs(
        s, [([[1]], [[1]]), ([[2]], [[2]])], [[3]]))
    assert bool(candidate) == ok
    assert s.call_generate.await_count == 3 + (ms >= 3200)
    if ms >= 3200:
        assert "input=[[2]] expected=[[2]] actual=[[1]]" in s.call_generate.await_args.args[0].prompt
    if ok:
        assert json.loads(candidate.answer) == [[3]]


@pytest.mark.parametrize("ms,count", [(3499, 8), (3500, 12), (5499, 12), (5500, 16)])
def test_views(ms, count, monkeypatch):
    monkeypatch.setenv("V7_ARC_BATCH", "1")
    s = session(ms)
    async def identity(req):
        return NS(text=req.prompt.split("--Test Input--\n")[1].split("\n仅")[0])
    s.call_generate.side_effect = identity
    grid = [[1, 2, 3], [4, 0, 6]]
    result = asyncio.run(ArcProgramSearch().vote_d4(s, [(grid, grid)], grid))
    assert result.meta["valid_votes"] == count == s.call_generate.await_count
    assert json.loads(result.answer) == grid


@pytest.mark.parametrize("ms,branches,cap,values,judge,answer", [
    (5499, 4, 448, [1, 2], True, "3"), (5500, 4, 576, [1], False, "1"),
    (6500, 6, 576, [2, 1, 2, 1, 2], False, "2"),
    (6500, 6, 576, [2, 1, 1, 2], True, "3"),
    (2200, 4, 448, [], True, "3"), (2199, 4, 448, [], False, "")])
def test_math(ms, branches, cap, values, judge, answer):
    s = session(ms)
    async def batch(reqs, **kwargs):
        assert len(reqs) == branches == len({r.temperature for r in reqs})
        assert all(r.max_tokens == cap and "Fraction" in r.prompt for r in reqs)
        return [NS(text=f"from fractions import Fraction\nresult=Fraction({i*v},{i})")
                for i, v in enumerate(values, 1)]
    s.call_generate_many = batch
    s.call_generate.return_value = NS(text="result=3")
    result = asyncio.run(MathSolver(sandbox).verify(s))
    assert s.call_generate.await_count == int(judge)
    assert result.answer == answer


@pytest.mark.parametrize("ms,patch,rounds", [
    (4999, "min(x,1)", 0), (5000, "min(x,1)", 2),
    (9000, "max(x,1)", 1), (9000, "x if x < 2 else 1/0", 1),
    (9000, "0", 1)])
def test_code(ms, patch, rounds):
    s = session(ms)
    prompts = []
    def code(expr):
        return "def f(x):\n    return " + expr
    async def generate(specs):
        if len(specs) > 1:
            return [code("0") if spec["tag"].startswith("C") else "assert f(2) == 2"
                    for spec in specs]
        prompts.append(specs[0]["prompt"])
        return [code(patch if len(prompts) == 1 else "x")]
    async def matrix(*args, **kwargs):
        return sandbox.verify_code_matrix(*args, **kwargs)
    result = asyncio.run(run_codet("def f(x):", ["assert f(0) == 0", "assert f(1) == 1"],
                                  generate, matrix, deep_session=s, budget_s=20))
    assert len(prompts) == rounds
    if prompts:
        assert "assert f(1) == 1" in prompts[0] and "actual=0" in prompts[0]
    if rounds == 2:
        assert "assert f(2) == 2" in prompts[1] and "actual=1" in prompts[1]
        assert result.repaired and result.code.endswith("return x")
    else:
        assert not result.repaired


def test_opponent_has_no_generation():
    from harness.solvers import ArcSolver, CodeSolver
    s = session()
    s.opponent_active = True
    s.call_generate_many = AsyncMock()
    for solver in (MathSolver(sandbox), CodeSolver(sandbox), ArcSolver(sandbox)):
        assert asyncio.run(solver.verify(s)) is None
    s.call_generate.assert_not_awaited()
    s.call_generate_many.assert_not_awaited()


def test_math_dispatch_and_repeat_vote():
    from harness.hybrid_decision import limit
    from serving.backend import GenerationRequest
    s = session()
    s.kind, s.backend, s.candidates = "math", NS(), []
    s.remaining_ms, s.submit_margin_ms = s.safe_remaining_ms, 300
    s.v8_speed, s.v8_prefill = 70, .15
    assert limit(s, GenerationRequest("[CALC]\nQ", max_tokens=576), 6).max_tokens == 576
    s.call_generate_many = AsyncMock(return_value=[NS(text="result="+v) for v in ("1","2","2")])
    assert asyncio.run(MathSolver(sandbox).verify(s)).answer == "2"
    s.call_generate.assert_not_awaited()


@pytest.mark.parametrize("remaining,rounds", [(4999, 1), (5000, 2)])
def test_code_exception_rollback(remaining, rounds):
    from harness.code_codet import TestCaseSpec, deep_debug
    s = session()
    lines = ["assert f(0) == 0", "assert f(1) == 1"]
    tests = [TestCaseSpec(line, "gold", 10, "public") for line in lines]
    source = "def f(x): return 1/0"
    initial = sandbox.verify_code_matrix([source], lines)[0]
    row = dict(crash=False, results=initial["cases"])
    prompts = []
    async def generate(specs):
        prompts.append(specs[0]["prompt"])
        s.safe_remaining_ms = lambda: remaining
        return ["def f(x): return " + ("0" if len(prompts) == 1 else "1")]
    async def matrix(*args, **kwargs):
        return sandbox.verify_code_matrix(*args, **kwargs)
    patch, passed = asyncio.run(deep_debug(s, "def f(x):", source, tests, row,
                                          generate, matrix, time.monotonic()+10))
    assert "ZeroDivisionError" in prompts[0] and lines[0] in prompts[0]
    assert len(prompts) == rounds and passed == 1 and patch.endswith("return 0")


def test_arc_registry_short_circuit():
    from harness.solvers import build_solver_registry
    s = session()
    s.solver = build_solver_registry(sandbox)["arc"]
    s.state["prompt"] = "--Example 0-- INPUT: [[1]] OUTPUT: [[1]] --Test Input-- [[2]]"
    s.call_generate.side_effect = [NS(text="def transform(grid): return [[0]]")] * 3 + [
        NS(text="def transform(grid): return grid")]
    result = asyncio.run(s.solver.verify(s))
    assert json.loads(result.answer) == [[2]] and s.call_generate.await_count == 4


def test_arc_disabled_paths(monkeypatch):
    from harness.arc_search import deep_views
    s = session()
    monkeypatch.setenv("V10_ARC_PURE_PROGRAM", "0")
    s.call_generate.return_value = NS(text="def transform(grid): return [[0]]")
    assert asyncio.run(ArcProgramSearch().search_programs(s, [([[1]], [[1]])], [[2]])) is None
    assert s.call_generate.await_count == 3 and deep_views(s) == 16
    monkeypatch.setenv("V10_ARC_DEEP_TTA", "0")
    assert deep_views(s) == 0


def test_disabled_calc_and_debug(monkeypatch):
    from harness.code_codet import TestCaseSpec, deep_debug
    monkeypatch.setenv("V10_MATH_DEEP_CALC", "0")
    monkeypatch.setenv("V10_CODE_DEEP_DEBUG", "0")
    s = session()
    s.call_generate_many = AsyncMock(return_value=[NS(text="result=1")] * 4)
    asyncio.run(MathSolver(sandbox, math_multi_calc=True).verify(s))
    reqs = s.call_generate_many.await_args.args[0]
    assert len(reqs) == 4 and max(r.max_tokens for r in reqs) <= 448
    row = dict(crash=False, results=[dict(passed=False)])
    asyncio.run(deep_debug(s, "def f(x):", "def f(x): return 0",
                           [TestCaseSpec("assert f(1)==1", "gold", 10, "public")],
                           row, s.call_generate, AsyncMock(), time.monotonic()+10))
    s.call_generate.assert_not_awaited()
