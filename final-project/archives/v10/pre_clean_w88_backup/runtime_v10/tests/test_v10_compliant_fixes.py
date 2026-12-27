import asyncio
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from harness import math_guard, math_fusion, native_gate, sandbox, solvers, v8, v10
from harness.arc_search import ArcProgramSearch

FLAGS = ("MATH_CLEAN", "PIC_EXTRACT", "CAST_TOP2", "RIDDLE_TIR", "ARC_PURE_PROGRAM")
run = asyncio.run


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for key in FLAGS:
        monkeypatch.setenv("V10_" + key, "0")
    monkeypatch.setenv("V10_DEFAULT", "1")
    for key in ("V9_DEFAULT", "V82_ON", "V71_IMAGES", "V76_PICTURE"):
        monkeypatch.setenv(key, "0")


def session(text="", ms=5000):
    return NS(state=dict(prompt="Q", image=b"public"), generation_id=1,
              is_current=lambda g: g == 1, opponent_active=False, is_purged=False,
              safe_remaining_ms=lambda: ms, candidates=[], excluded_answers=set(),
              is_excluded=lambda x: False, solver=NS(sandbox=sandbox),
              numeric_first=None, math_numeric_evidence=[],
              call_generate=AsyncMock(return_value=NS(text=text)))


@pytest.mark.parametrize("key", FLAGS)
def test_master_and_independent_flag(monkeypatch, key):
    monkeypatch.setenv("V10_" + key, "1")
    assert [f for f in FLAGS if v10.enabled(f)] == [key]
    monkeypatch.setenv("V10_DEFAULT", "0")
    assert not v10.enabled(key)


@pytest.mark.parametrize("on", [False, True])
def test_calc(monkeypatch, on):
    monkeypatch.setenv("V10_MATH_CLEAN", str(int(on)))
    s = session("result = 56.00000000000001")
    c = run(solvers.MathSolver(sandbox).verify(s))
    assert c.answer == ("56" if on else "56.00000000000001")
    assert math_guard.strict_numeric("56.00000000000001") == "56.00000000000001"
    assert math_guard.calc_numeric(2.125) == "2.125"
    cap = 448 if on else 160
    assert s.call_generate.call_args.args[0].max_tokens == cap
    generate = AsyncMock(return_value=[])
    run(math_fusion.run_math_multi_calc("Q", None, "", False, generate, None))
    specs = generate.call_args.args[0]
    assert len(specs) == 4
    for spec in specs:
        assert spec["max_tokens"] == cap
        assert ("fractions.Fraction" in spec["prompt"]) == on


@pytest.mark.parametrize("on,reply,expected", [(False, "答案：13", "8"),
    (True, "核对后\n最终答案：13.0", "13"), (True, "可能是13", "8")])
def test_review(monkeypatch, on, reply, expected):
    monkeypatch.setenv("V10_MATH_CLEAN", str(int(on)))
    monkeypatch.setenv("V82_ON", "1")
    review = NS(state="closed", answer=reply, continuation=False, preview=False, after_view=False)
    monkeypatch.setattr(native_gate, "solve", AsyncMock(return_value=review))
    baseline = dict(chosen="8", conflict=True, valid=True, confidence=.8)
    assert run(native_gate.math(session(), baseline, "8"))["chosen"] == expected


@pytest.mark.parametrize("on", [False, True])
def test_picture(monkeypatch, on):
    monkeypatch.setenv("V10_PIC_EXTRACT", str(int(on)))
    s = session("画面描述\n答案：《短词》")
    solver = solvers.PictureSolver()
    best = run(solver.fast(s))
    assert best.answer == ("短词" if on else "画面描述")
    assert (v10.PICTURE in s.call_generate.call_args.args[0].prompt) == on
    if on:
        s.best_candidate = lambda: best
        reply = NS(state="closed", answer="核心实体：『新词』", continuation=False,
                   preview=False, after_view=False)
        monkeypatch.setattr(native_gate, "solve", AsyncMock(return_value=reply))
        assert run(solver.verify(s)).answer == "新词"


@pytest.mark.parametrize("on,ms,p,reverse,flip", [
    (0, 2500, .54, True, False), (1, 2499, .54, True, False),
    (1, 2500, .56, True, False), (1, 2500, .54, False, False),
    (1, 2500, .54, True, True)])
def test_cast(monkeypatch, on, ms, p, reverse, flip):
    monkeypatch.setenv("V10_CAST_TOP2", str(on))
    s = session(ms=ms)
    s.state["prompt"] = "候选名单：\n" + "\n".join(
        f"{k} name{i}" for i, k in enumerate("ABCDEFGHI"))
    orders = []
    async def score(prompt, ids, image):
        if len(ids) == 9:
            return NS(probs=[p, 1-p] + [0]*7)
        assert image == b"public" and "name2" not in prompt
        orders.append(prompt)
        await asyncio.sleep(0)
        assert len(orders) == 2
        return NS(probs=[.8,.2] if reverse and "A name1" in prompt else [.2,.8])
    s.call_score = score
    solver = solvers.CastSolver()
    candidate = run(solver.fast(s))
    assert candidate.answer == ("name1" if flip else "name0")
    if flip:
        s.candidates.append(candidate)
        assert run(solver.verify(s)) is None
    assert len(orders) == (2 if on and ms >= 2500 and p < .56 else 0)


@pytest.mark.parametrize("on,ms,text,answer,cap", [
    (0, 3000, "字", "字", 32), (1, 2999, "字", "字", 32),
    (1, 3000, "答案：字", "字", 256),
    (1, 3000, "```python\nresult = sum(range(5))\n```", "10", 256)])
def test_riddle(monkeypatch, on, ms, text, answer, cap):
    monkeypatch.setenv("V10_RIDDLE_TIR", str(on))
    s = session(text, ms)
    assert run(solvers.RiddleSolver(sandbox).fast(s)).answer == answer
    assert s.call_generate.call_args.args[0].max_tokens == cap


@pytest.mark.parametrize("on,body,valid", [(0, "grid", False), (1, "grid", True),
    (1, "[[1]]", False), (1, "grid if grid != [[3]] else 1/0", False)])
def test_arc(monkeypatch, on, body, valid):
    monkeypatch.setenv("V10_ARC_PURE_PROGRAM", str(on))
    s = session("[SIZE] 1x1\n```python\ndef transform(grid):\n    return " + body + "\n```")
    pairs = [([[1]], [[1]]), ([[2]], [[2]])]
    c = run(ArcProgramSearch(k=1).search_programs(s, pairs, [[3]]))
    assert ("[SIZE]" in s.call_generate.call_args.args[0].prompt) == bool(on)
    assert bool(c) == valid
    if valid:
        assert json.loads(c.answer) == [[3]]


def test_clean_tree(monkeypatch):
    monkeypatch.setenv("V8_ARENA_P0", "1")
    assert not v8.on("ARENA_P0")
    removed = set("arc_turbo arc_dsl_v8 arc_objects arc_relations arc_more arc_v6 "
                  "arc_cpu_solver arc_consistency numeric_evidence fact_calc quantities object20".split())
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

    monkeypatch.setenv("V8_FLEX_BUDGET", "1")
    s = session()
    s.kind, s.backend, s.remaining_ms = "math", NS(), lambda: 7000
    s.v8_speed, s.v8_prefill, s.submit_margin_ms = 70, .15, 300
    req = GenerationRequest("[CALC]\nQ", max_tokens=448)
    assert hybrid_decision.limit(s, req, 4).max_tokens < 448
    monkeypatch.setenv("V10_MATH_CLEAN", "1")
    assert hybrid_decision.limit(s, req, 4).max_tokens == 448


@pytest.mark.parametrize("good", [False, True])
def test_combined_arc_fallback(monkeypatch, good):
    for key in FLAGS:
        monkeypatch.setenv("V10_" + key, "1")
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_ARC_COLOR_TTA", "1")
    body = "grid" if good else "[[0]]"
    s = session("[SIZE] 1x1\ndef transform(grid):\n    return " + body)
    s.state["prompt"] = "--Example 1-- INPUT: [[1]] OUTPUT: [[1]] --Test Input-- [[2]]"
    vote = AsyncMock(return_value=NS(valid=True, source="tta"))
    solver = solvers.ArcSolver(sandbox, program_search_fn=ArcProgramSearch(k=1).search_programs,
                               d4_vote_fn=vote)
    result = run(solver.verify(s))
    assert result.source == ("arc_program_search" if good else "tta")
    assert vote.await_count == int(not good)
