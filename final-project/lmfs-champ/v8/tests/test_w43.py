import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from harness import arc_search as arc, code_codet as code, cast_ensemble as cast, v9, solvers


@pytest.mark.parametrize("flag", ["ARC_COLOR_TTA", "CODE_DIVERSE_CODET", "CAST_MULTI_CROP"])
def test_independent(monkeypatch, flag):
    monkeypatch.setenv("V9_"+flag, "1")
    monkeypatch.setenv("V9_DEFAULT", "0")
    assert not v9.trial(flag)
    monkeypatch.setenv("V9_DEFAULT", "1")
    assert v9.trial(flag)
    monkeypatch.delenv("V9_"+flag)
    assert not v9.trial(flag)


@pytest.mark.parametrize("op", arc.D4_OPS)
def test_roundtrip(op):
    grid = [list(range(5)), list(range(5, 10))]
    for shift in (1, 4, 7, 2, 5, 8):
        colored = arc.recolor(grid, shift)
        assert colored[0][0] == 0 and sorted(sum(colored, [])) == list(range(10))
        assert arc.invert_d4(arc.recolor(arc.apply_d4(colored, op), -shift), op) == grid


def test_behavior(monkeypatch):
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_CODE_DIVERSE_CODET", "1")
    tests = [code.TestCaseSpec("", tier, 1, "") for tier in ("gold", "silver", "silver")]
    candidates = [dict(code=str(i), valid=True, is_c0=i == 0) for i in range(6)]
    matrix = [dict(results=[dict(passed=i < 3), dict(passed=True),
                            dict(passed=False, actual=str(value), error="AssertionError")])
              for i, value in enumerate([1, 2, 2, 3, 3, 3])]
    clusters, _ = code.cluster_and_score_codet(candidates, tests, matrix)
    assert code.consensus_cluster(clusters, 1)["members"] == ["C1", "C2"]


def test_public_shortcut(monkeypatch):
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_CODE_DIVERSE_CODET", "1")
    monkeypatch.setenv("V9_CODE_DOCTEST", "0")
    monkeypatch.setattr(solvers, "_extract_public_code_tests", lambda state: ["assert f(0)==0"])
    session = NS(state={}, best_candidate=lambda: NS(valid=True, meta={"tests_passed": 1}))
    assert asyncio.run(solvers.CodeSolver(object(), code_codet=True).verify(session)) is None


@pytest.mark.parametrize("p", [.51, .71, .95])
def test_cast(p):
    names = list("ABCDEFGHI")
    def view(a, n=3):
        return cast.combine_cast_orders(names, [dict(zip(names, [a, 1-a]+[0]*7))]*n)
    full = view(p)
    fused = cast.fuse_visible(names, full, view(.01))
    assert fused.probs["A"] == pytest.approx(.65*p+.0035 if p < .7 else p)
    assert fused.best_name == ("B" if p < .7 else "A")
    assert cast.fuse_visible(names, full, view(.01, 2)) is full


@pytest.mark.parametrize("enabled,expected", [(False, 8), (True, 14)])
def test_arc_views(monkeypatch, enabled, expected):
    monkeypatch.setenv("V9_DEFAULT", str(int(enabled)))
    monkeypatch.setenv("V9_ARC_COLOR_TTA", "1")
    grid = [[0, 1, 2], [3, 4, 5]]

    async def echo(req):
        text = req.prompt.split("--Test Input--\n")[1].split("\n仅")[0]
        return NS(text=text)

    session = NS(max_inflight=4, safe_remaining_ms=lambda: 3000,
                 is_current=lambda gen: True, call_generate=echo)
    engine = arc.ArcProgramSearch()
    votes, attempted, _ = asyncio.run(engine._batch_views(session, [(grid, grid)], grid, 1))
    assert len(attempted) == expected
    assert votes == {arc.pp.grid_to_official_json(grid): expected}

    async def wrong_shape(req):
        return NS(text="0")

    session.call_generate = wrong_shape
    assert not asyncio.run(engine._batch_views(session, [(grid, grid)], grid, 1))[0]


def test_diverse_specs(monkeypatch):
    monkeypatch.setenv("V9_DEFAULT", "1")
    monkeypatch.setenv("V9_CODE_DIVERSE_CODET", "1")
    seen = []

    async def generate(specs):
        seen.extend(specs)
        return [None] * len(specs)

    asyncio.run(code.run_codet("def f(x):", [], generate, None, enable_repair=False))
    assert [s["temperature"] for s in seen if s["tag"].startswith("C")] == [0, .3, .5, .65, .3, .5]
    assert len(seen) == 9
