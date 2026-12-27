import asyncio
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from harness import math_guard, math_fusion, native_gate, sandbox, solvers
from harness.arc_search import ArcProgramSearch

run = asyncio.run


def session(text="", ms=5000):
    return NS(
        state=dict(prompt="Q", image=b"public"),
        generation_id=1,
        is_current=lambda g: g == 1,
        opponent_active=False,
        is_purged=False,
        safe_remaining_ms=lambda: ms,
        candidates=[],
        excluded_answers=set(),
        is_excluded=lambda x: False,
        solver=NS(sandbox=sandbox),
        numeric_first=None,
        math_numeric_evidence=[],
        call_generate=AsyncMock(return_value=NS(text=text)),
    )


def test_calc():

    session("result = 56.00000000000001")
    assert math_guard.calc_numeric(56.00000000000001) == "56"
    assert math_guard.strict_numeric("56.00000000000001") == "56.00000000000001"
    assert math_guard.calc_numeric(2.125) == "2.125"
    cap = 448
    generate = AsyncMock(return_value=[])
    run(math_fusion.run_math_multi_calc("Q", None, "", False, generate, None))
    specs = generate.call_args.args[0]
    assert len(specs) == 4
    for spec in specs:
        assert spec["max_tokens"] == cap
        assert "fractions.Fraction" in spec["prompt"]


@pytest.mark.parametrize("reply,expected", [("核对后\n最终答案：13.0", "13"), ("可能是13", "8")])
def test_review(monkeypatch, reply, expected):
    review = NS(state="closed", answer=reply, continuation=False, preview=False, after_view=False)
    monkeypatch.setattr(native_gate, "solve", AsyncMock(return_value=review))
    baseline = dict(chosen="8", conflict=True, valid=True, confidence=0.8)
    assert run(native_gate.math(session(), baseline, "8"))["chosen"] == expected


def test_picture():

    s = session("画面描述\n答案：《短词》")
    solver = solvers.PictureSolver()
    best = run(solver.fast(s))
    assert best.answer == "画面描述"


def test_cast():
    s = session()
    s.state["prompt"] = "候选名单：\n" + "\n".join(f"{k} name{i}" for i, k in enumerate("ABCDEFGHI"))
    s.call_score = AsyncMock(return_value=NS(probs=[0.54, 0.46] + [0] * 7))
    assert run(solvers.CastSolver().fast(s)).answer == "name0"
    assert s.call_score.await_count == 3


def test_riddle():
    text, ms, answer, cap = "字", 3000, "字", 32
    s = session(text, ms)
    assert run(solvers.RiddleSolver(sandbox).fast(s)).answer == answer
    assert s.call_generate.call_args.args[0].max_tokens == cap


@pytest.mark.parametrize(
    "body,valid", [("grid", True), ("[[1]]", False), ("grid if grid != [[3]] else 1/0", False)]
)
def test_arc(body, valid):
    s = session("[SIZE] 1x1\n```python\ndef transform(grid):\n    return " + body + "\n```")
    pairs = [([[1]], [[1]]), ([[2]], [[2]])]
    c = run(ArcProgramSearch(k=1).search_programs(s, pairs, [[3]]))
    assert "[SIZE]" in s.call_generate.call_args.args[0].prompt
    assert bool(c) == valid
    if valid:
        assert json.loads(c.answer) == [[3]]


def test_clean_tree(monkeypatch):
    removed = set(
        "arc_turbo arc_dsl_v8 arc_objects arc_relations arc_more arc_v6 "
        "arc_cpu_solver arc_consistency numeric_evidence fact_calc quantities object20".split()
    )
    for path in Path(__file__).resolve().parents[1].rglob("*.py"):
        assert path.stem not in removed
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
                assert not removed.intersection(part for name in names for part in name.split("."))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name != "_last_resort"


def test_dispatch_cap(monkeypatch):
    from harness import hybrid_decision
    from serving.backend import GenerationRequest

    s = session()
    s.kind, s.backend, s.remaining_ms = "math", NS(), lambda: 7000
    s.v8_speed, s.v8_prefill, s.submit_margin_ms = 70, 0.15, 300
    req = GenerationRequest("[CALC]\nQ", max_tokens=448)
    assert hybrid_decision.limit(s, req, 4).max_tokens == 448


@pytest.mark.parametrize("good", [False, True])
def test_combined_arc_fallback(monkeypatch, good):
    body = "grid" if good else "[[0]]"
    s = session("[SIZE] 1x1\ndef transform(grid):\n    return " + body)
    s.state["prompt"] = "--Example 1-- INPUT: [[1]] OUTPUT: [[1]] --Test Input-- [[2]]"
    vote = AsyncMock(return_value=NS(valid=True, source="tta"))
    solver = solvers.ArcSolver(
        sandbox, program_search_fn=ArcProgramSearch(k=1).search_programs, d4_vote_fn=vote
    )
    result = run(solver.verify(s))
    assert result.source == ("arc_program_search" if good else "tta")
    assert vote.await_count == int(not good)
