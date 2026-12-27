import asyncio
import json
import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from harness import sandbox, v10
from harness.arc_search import ArcProgramSearch
from harness.solvers import MathSolver
from harness.session import QuestionSession


def session(ms=9000):
    return NS(
        state={"prompt": "Q"},
        own_answer_turn=True,
        opponent_active=False,
        generation_id=1,
        is_current=lambda g: g == 1,
        safe_remaining_ms=lambda: ms,
        solver=NS(sandbox=sandbox),
        max_inflight=6,
        best_candidate=lambda: None,
        numeric_first=None,
        is_excluded=lambda x: False,
        call_generate=AsyncMock(),
    )


def test_preview_and_turn():
    async def run():
        solver = NS(fast=AsyncMock(return_value=None), verify=AsyncMock(return_value=None))
        s = QuestionSession("q", "arc", NS(), solver=solver, deadline_s=time.monotonic() + 10)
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


@pytest.mark.parametrize("ms,count", [(3499, 14), (3500, 12), (5499, 12), (5500, 16)])
def test_views(ms, count, monkeypatch):
    s = session(ms)

    async def identity(req):
        return NS(text=req.prompt.split("--Test Input--\n")[1].split("\n仅")[0])

    s.call_generate.side_effect = identity
    grid = [[1, 2, 3], [4, 0, 6]]
    result = asyncio.run(ArcProgramSearch().vote_d4(s, [(grid, grid)], grid))
    assert result.meta["valid_votes"] == count == s.call_generate.await_count
    assert json.loads(result.answer) == grid


def test_opponent_has_no_generation():
    from harness.solvers import ArcSolver, CodeSolver

    s = session()
    s.opponent_active = True
    s.call_generate_many = AsyncMock()
    for solver in (MathSolver(sandbox), CodeSolver(sandbox), ArcSolver(sandbox)):
        assert asyncio.run(solver.verify(s)) is None
    s.call_generate.assert_not_awaited()
    s.call_generate_many.assert_not_awaited()


def test_arc_disabled_paths(monkeypatch):
    from harness.arc_search import deep_views

    s = session()
    s.call_generate.return_value = NS(text="def transform(grid): return [[0]]")
    assert asyncio.run(ArcProgramSearch().search_programs(s, [([[1]], [[1]])], [[2]])) is None
    assert s.call_generate.await_count == 3 and deep_views(s) == 16


def test_disabled_calc_and_debug(monkeypatch):
    s = session()
    s.aborted_request_ids = set()
    s.excluded_answers = set()
    s.is_purged = False
    s.candidates = []
    s.call_generate_many = AsyncMock(return_value=[NS(text="result=1", finish_reason="stop")])
    asyncio.run(MathSolver(sandbox).verify(s))
    reqs = [c.args[0][0] for c in s.call_generate_many.await_args_list]
    assert 2 <= len(reqs) <= 4 and all(r.max_tokens == 448 for r in reqs)


def test_production_routes():
    from serving.backend import VLLMBackend, subject_scope
    from harness.solvers import build_solver_registry
    from harness.code_codet import _cell_signature

    async def check():
        async with VLLMBackend("base_mb") as backend:
            registry = build_solver_registry(sandbox)
            assert len(registry) == 8
            for kind in registry:
                with subject_scope(kind):
                    assert backend.routed_model() == {
                        "picture": "pic3",
                        "riddle": "pic3",
                        "cast": "cast-v8",
                    }.get(kind, "base_mb")
                assert backend.routed_model() == "base_mb"
                assert v10.deepen(kind) == (kind in ("arc", "code"))
            assert registry["cast"].kind == "cast"
            assert _cell_signature({"actual": "1"}) != _cell_signature({"actual": "2"})

    asyncio.run(check())


def test_diverse_codet():
    from harness.code_codet import run_codet

    generate = AsyncMock(return_value=[])
    asyncio.run(run_codet("def f(x):", [], generate, AsyncMock()))
    specs = generate.await_args_list[0].args[0]
    assert [r["temperature"] for r in specs[:6]] == [0, 0.3, 0.5, 0.65, 0.3, 0.5]
    assert [r["tag"] for r in specs[6:]] == ["T0", "T1", "T2"]
    assert "区分常见错误实现" in specs[-1]["prompt"]


def test_registry_matches_program_without_repair():
    from harness.solvers import build_solver_registry

    s = session()
    s.solver = build_solver_registry(sandbox)["arc"]
    s.state["prompt"] = "--Example 0-- INPUT: [[1]] OUTPUT: [[1]] --Test Input-- [[2]]"
    s.call_generate.return_value = NS(text="def transform(grid): return grid")
    answer = asyncio.run(s.solver.verify(s))
    assert json.loads(answer.answer) == [[2]]
    assert s.call_generate.await_count == 3
    assert all("[SIZE]" in c.args[0].prompt for c in s.call_generate.await_args_list)


def test_stitch_mean(monkeypatch):
    from harness import solvers
    from harness.cast_ensemble import combine_cast_orders

    names = list("ABCDEFGHI")

    def row(k):
        return {n: (0.52 if n == k else 0.06) for n in names}

    base = combine_cast_orders(names, [row(k) for k in "ABA"])
    extra = combine_cast_orders(names, [row(k) for k in "BBB"])
    s = session()
    s.state["tiles"] = [1, 5]
    s.excluded_answers = set()
    s.is_purged = False
    s.call_score = AsyncMock()
    monkeypatch.setattr(solvers, "review_view", AsyncMock(return_value=(b"stitched",)))
    monkeypatch.setattr(solvers, "score_cast_ensemble", AsyncMock(return_value=extra))
    result, meta = asyncio.run(
        solvers.CastSolver()._confirm(s, time.monotonic(), "", b"original", names, base)
    )
    assert meta["decision"] == "stitch_mean" and result.best_name == "B"
    assert result.valid_orders == 6


def test_deep_debug_repairs_and_rejects_regression():
    from harness.code_codet import TestCaseSpec, deep_debug

    s = session(ms=15000)
    raw = "def f(x):"
    tests = [
        TestCaseSpec("assert f(0) == 0", "gold", 10, "public"),
        TestCaseSpec("assert f(2) == 4", "silver", 3, "gen"),
    ]
    bad_row = {
        "crash": False,
        "results": [
            {"passed": False, "actual": "None", "expected": "0", "error": "ZeroDivisionError"},
            {"passed": True, "actual": "4", "expected": "4", "error": ""},
        ],
    }
    prompts = []

    async def gen(specs):
        prompts.append(specs[0]["prompt"])
        return ["def f(x):\n    return x * x"]

    async def verify(codes, lines, timeout_s=1.0, total_timeout_s=1.0):
        assert codes == ["def f(x):\n    return x * x"]
        return [
            {
                "status": "done",
                "crash": False,
                "results": [
                    {"passed": True, "actual": "0", "expected": "0", "error": ""},
                    {"passed": True, "actual": "4", "expected": "4", "error": ""},
                ],
            }
        ]

    patch, passed = asyncio.run(
        deep_debug(s, raw, "def f(x):\n    return 1 // x", tests, bad_row, gen, verify, time.monotonic() + 10)
    )
    assert len(prompts) == 1
    assert "ZeroDivisionError" in prompts[0] and "assert f(0) == 0" in prompts[0]
    assert patch == "def f(x):\n    return x * x" and passed == 1

    # Low remaining time (< 5000 ms) must stop immediately without calling generate.
    s_low = session(ms=4999)
    gen_low = AsyncMock()
    patch2, passed2 = asyncio.run(
        deep_debug(s_low, raw, "def f(x):\n    return 1 // x", tests, bad_row, gen_low, verify, time.monotonic() + 10)
    )
    gen_low.assert_not_awaited()
    assert patch2 == "def f(x):\n    return 1 // x" and passed2 == 0


def test_deep_debug_stops_when_no_strict_improvement():
    from harness.code_codet import TestCaseSpec, deep_debug

    s = session(ms=15000)
    raw = "def f(x):"
    tests = [TestCaseSpec("assert f(0) == 0", "gold", 10, "public")]
    bad_row = {
        "crash": False,
        "results": [{"passed": False, "actual": "1", "expected": "0", "error": "AssertionError"}],
    }
    gen = AsyncMock(return_value=["def f(x):\n    return 2"])

    async def verify(codes, lines, timeout_s=1.0, total_timeout_s=1.0):
        return [
            {
                "status": "done",
                "crash": False,
                "results": [{"passed": False, "actual": "2", "expected": "0", "error": "AssertionError"}],
            }
        ]

    patch, passed = asyncio.run(
        deep_debug(s, raw, "def f(x):\n    return 1", tests, bad_row, gen, verify, time.monotonic() + 10)
    )
    assert patch == "def f(x):\n    return 1" and passed == 0
    assert gen.await_count == 1


def test_zero_experiment_flags_in_runtime_v10():
    from pathlib import Path
    import re

    root = Path(__file__).resolve().parents[1]
    pat = re.compile(r"\bV(?:6|7|8|9|10)_(?!PORT\b)[A-Z0-9_]+\b")
    hits = []
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        found = pat.findall(text)
        if found:
            hits.append((str(path.relative_to(root)), sorted(set(found))))
    assert not hits, f"Unexpected experiment flags in production runtime_v10: {hits}"
