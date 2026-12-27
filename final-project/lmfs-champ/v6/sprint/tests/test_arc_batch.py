"""Opt-in D4 scheduling, partial consensus and cleanup with synthetic grids only."""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from contracts import prompt_protocol as pp
from harness import trace_log
from harness.arc_search import ArcProgramSearch, D4_OPS, _build_transformed_arc_prompt, apply_d4
from harness.session import Candidate, QuestionSession
from harness.solvers import ArcSolver


GRID = [[1, 2, 3], [4, 5, 6]]
OTHER = [[0, 0, 0], [0, 0, 0]]


class Stub:
    def __init__(self, grid=GRID):
        self.grid = grid
        self.ops = {_build_transformed_arc_prompt([(grid, grid)], grid, op): op for op in D4_OPS}
        self.programs = []
        self.views = []
        self.active = set()
        self.peak = 0
        self.cancelled = []
        self.responses = {}
        self.four_active = asyncio.Event()

    async def generate(self, req):
        self.active.add(req.request_id)
        try:
            if req.prompt.startswith("[PROGRAM]"):
                self.programs.append(req.request_id)
                value = self.responses.get("program", "")
            else:
                op = self.ops[req.prompt]
                self.views.append(op)
                self.peak = max(self.peak, len(self.active))
                if self.peak == 4:
                    self.four_active.set()
                value = self.responses.get(op, self.grid)
            await asyncio.sleep(0)
            if value is None:
                await asyncio.Event().wait()
            if isinstance(value, Exception):
                raise value
            if isinstance(value, list):
                value = pp.grid_to_compact(apply_d4(value, op))
            return SimpleNamespace(text=value)
        finally:
            self.active.remove(req.request_id)

    async def cancel(self, rid):
        self.cancelled.append(rid)


def make_session(backend, *, cap=0.6, limit=6, programs=False):
    engine = ArcProgramSearch()
    solver = ArcSolver(sandbox=SimpleNamespace(), search_budget_s=cap,
                       program_search_fn=engine.search_programs if programs else None,
                       d4_vote_fn=engine.vote_d4)
    if not programs:
        solver.sandbox = None
    g = json.dumps(backend.grid)
    prompt = f"--Example 0--\nINPUT:\n{g}\nOUTPUT:\n{g}\n--Test Input--\n{g}"
    return QuestionSession("synthetic", "arc", backend, solver=solver, state={"prompt": prompt},
                           deadline_s=8, max_inflight=limit)


@pytest.mark.parametrize("batch,limit,peak", [(False, 6, 1), (True, 6, 4), (True, 2, 2)])
def test_distinct_rectangular_views(monkeypatch, batch, limit, peak):
    monkeypatch.setenv("V7_ARC_BATCH", "1" if batch else "0")
    backend = Stub()
    s = make_session(backend, limit=limit)
    result = asyncio.run(s.solver.verify(s))
    assert backend.peak == peak and set(backend.views) == set(D4_OPS)
    assert backend.views[:2] == (["rot90", "flip_h"] if batch else ["id", "flip_h"])
    assert json.loads(result.answer) == GRID and result.meta["valid_votes"] == 8
    assert result.meta["stage_completed"] == 8 and not s.active_request_ids()


@pytest.mark.parametrize("grid,share", [(GRID, 0.35), ([[1] * 16] * 16, 0.60)])
def test_slow_programs_leave_grid_budget(monkeypatch, grid, share):
    monkeypatch.setenv("V7_ARC_BATCH", "1")
    events = {}
    monkeypatch.setattr(trace_log, "emit", lambda name, **kw: events.update({name: kw}))
    backend = Stub(grid)
    backend.responses["program"] = None
    s = make_session(backend, programs=True)
    result = asyncio.run(s.solver.verify(s))
    assert len(backend.programs) == 3 and set(backend.cancelled) == set(backend.programs)
    budget = events["arc_budget"]
    total = budget["program_ms"] + budget["d4_reserve_ms"]
    assert total <= 601 and abs(budget["d4_reserve_ms"] / total - share) < 0.01
    assert json.loads(result.answer) == grid and not s.active_request_ids()
    if grid != GRID:
        assert len(backend.views) == 1  # All eight prompts are identical.


def test_partial_votes_survive_failed_slow_and_malformed_views(monkeypatch):
    monkeypatch.setenv("V7_ARC_BATCH", "1")
    backend = Stub()
    backend.responses = {"rot90": None, "flip_h": RuntimeError("mock"), "transpose": "0"}
    s = make_session(backend, cap=0.25)
    started = time.monotonic()
    result = asyncio.run(s.solver.verify(s))
    assert time.monotonic() - started < 0.7
    assert result.meta["valid_votes"] == 5 and json.loads(result.answer) == GRID
    assert len(backend.cancelled) == 1 and not backend.active and not s.active_request_ids()


@pytest.mark.parametrize("n", [1, 4])
def test_single_vote_or_tie_preserves_fast(monkeypatch, n):
    monkeypatch.setenv("V7_ARC_BATCH", "1")
    backend = Stub()
    backend.responses = {op: (GRID if i < n else OTHER if n == 4 else "") for i, op in enumerate(D4_OPS)}
    s = make_session(backend)
    fast = Candidate(pp.grid_to_official_json(OTHER), 0.60, True, "arc_fast_grid", time.monotonic())
    s.record_candidate(fast)
    assert asyncio.run(s.solver.verify(s)) is None and s.best_candidate() is fast


def test_cancel_aborts_active_views_and_never_starts_queued_views(monkeypatch):
    monkeypatch.setenv("V7_ARC_BATCH", "1")

    async def run():
        backend = Stub()
        backend.responses = dict.fromkeys(D4_OPS)
        s = make_session(backend)
        task = asyncio.create_task(s.solver.verify(s))
        await asyncio.wait_for(backend.four_active.wait(), timeout=1)
        active = set(backend.active)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        assert len(backend.views) == len(backend.cancelled) == len(active) == 4
        assert set(backend.cancelled) == active and not backend.active and not s.active_request_ids()
    asyncio.run(run())
