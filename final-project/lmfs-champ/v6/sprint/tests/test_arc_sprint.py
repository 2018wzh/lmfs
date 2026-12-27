"""Synthetic ARC regressions. No bank, model service, or real clock deadline over 1 s."""
import asyncio
import json
import random
import time
from types import SimpleNamespace

import pytest

from contracts import prompt_protocol as pp
from harness import arc_more, trace_log
from harness.arc_search import ARC_DEADLINE, ArcProgramSearch
from harness.session import Candidate, QuestionSession
from harness.solvers import ArcSolver


PAIRS = [([[1, 1], [0, 0]], [[1, 1], [0, 0]])]
TEST = [[2, 0], [3, 1]]
IDENTITY = "def transform(grid): return grid"
FLIP = "def transform(grid): return [row[::-1] for row in grid]"


def prompt(pairs, test):
    examples = "".join(
        f"--Example {i}--\nINPUT:\n{json.dumps(x)}\nOUTPUT:\n{json.dumps(y)}\n"
        for i, (x, y) in enumerate(pairs)
    )
    return examples + "--Test Input--\n" + json.dumps(test)


class Backend:
    def __init__(self, programs=(), grids=()):
        self.programs = iter(programs)
        self.grids = iter(grids)
        self.prompts = []
        self.views = []
        self.cancelled = []
        self.blocked = asyncio.Event()

    async def generate(self, request):
        if request.regex:
            self.views.append(request.request_id)
            result = next(self.grids, "")
        else:
            self.prompts.append((request.prompt, request.max_tokens, request.temperature))
            result = next(self.programs, "")
        if result is None:
            self.blocked.set()
            await asyncio.Event().wait()
        return SimpleNamespace(text=result)

    async def cancel(self, request_id):
        self.cancelled.append(request_id)


def check(program, pairs, test, timeout):
    assert timeout > 0
    if program == IDENTITY:
        transform = lambda grid: grid
    elif program == FLIP:
        transform = lambda grid: [row[::-1] for row in grid]
    else:
        return {"status": "failed", "passed": 0}
    return {"status": "done", "passed": sum(transform(x) == y for x, y in pairs),
            "test_output": transform(test)}


def session(backend, cap=0.5, cpu=False, data=None):
    engine = ArcProgramSearch(enable_cpu_solver=cpu)
    solver = ArcSolver(sandbox=SimpleNamespace(run_arc_program=check),
                       program_search_fn=engine.search_programs, d4_vote_fn=engine.vote_d4,
                       search_budget_s=cap)
    return QuestionSession("synthetic", "arc", backend, solver=solver, deadline_s=10,
                           state={"prompt": data or prompt(PAIRS, TEST)})


def test_color_mapping_permutations():
    rng = random.Random(817)

    def sample(colors):
        while True:
            grid = [[rng.randrange(colors) for _ in range(5)] for _ in range(3)]
            if len(set(arc_more.flatten(grid))) == colors:
                return grid

    def transform(grid):
        return [[7 if c == 2 else c for c in r[1:] + r[:1]] for r in grid]

    for _ in range(100):
        a, b, x = sample(2), sample(3), sample(3)
        demos = [(g, transform(g)) for g in (a, b)]
        for order in (demos, demos[::-1]):
            assert arc_more.solve_arc_cpu(order, x)["output"] == transform(x)
        assert arc_more.solve_arc_cpu([(a, sample(3)), (b, sample(3))], x) is None


def test_mapping_rejects_inconsistent_or_unseen_colors():
    a = [[1, 0, 0, 1, 0]]
    b = [[0, 1, 2, 1, 0]]
    demos = [(a, [[0, 0, 1, 0, 1]]), (b, [[1, 7, 1, 0, 0]])]
    for order in (demos, demos[::-1]):
        assert arc_more.second(order, [[0, 1, 3, 1, 0]], 180) is None
        assert arc_more.second(order + [(a, [[0, 0, 4, 0, 4]])], b, 180) is None


def test_relation_opt_in(monkeypatch):
    rng = random.Random(534)

    def grid():
        return [[rng.choice([0, 0, 0, 2, 3, 4]) for _ in range(5)] for _ in range(5)]

    def halo(g):
        def paint(y, x):
            around = [(y-1, x), (y+1, x), (y, x-1), (y, x+1)]
            neighbor = any(g[i][j] for i, j in around if 0 <= i < 5 and 0 <= j < 5)
            return g[y][x] or (7 if neighbor else 0)
        return [[paint(i, j) for j in range(5)] for i in range(5)]

    a, b, x = grid(), grid(), grid()
    task = prompt([(g, halo(g)) for g in (a, b)], x)
    monkeypatch.setenv("V6_ARC_RULES", "2")
    monkeypatch.delenv("V7_ARC_EXTRA", raising=False)
    base = session(Backend(), cpu=True, data=task)
    assert asyncio.run(base.solver.verify(base)) is None
    monkeypatch.setenv("V7_ARC_EXTRA", "1")
    extra = session(Backend(), cpu=True, data=task)
    result = asyncio.run(extra.solver.verify(extra))
    assert result.source == "arc_cpu_solver" and json.loads(result.answer) == halo(x)
    assert result.meta["rule"].startswith("v6_relation_") and not extra.backend.prompts


def test_shared_cap_cancels_fourth_view_no_restarts(monkeypatch):
    events = []
    monkeypatch.setattr(trace_log, "emit", lambda event, **kw: events.append((event, kw)))
    backend = Backend(grids=["11\n11"] * 3 + [None])
    s = session(backend, cap=0.25)
    start = time.monotonic()
    result = asyncio.run(s.solver.verify(s))
    assert time.monotonic() - start < 0.8
    assert len(backend.prompts) == len(set(backend.prompts)) == 3
    assert len(backend.views) == 4 and backend.cancelled == [backend.views[-1]]
    assert result.meta["stage_completed"] == 2 and result.meta["valid_votes"] == 3
    assert s.active_request_ids() == ()
    assert {"arc_programs", "arc_d4"} <= {event for event, _ in events}


@pytest.mark.parametrize("block_program", [True, False])
def test_external_cancel_propagates(block_program):
    async def run():
        backend = Backend(programs=[None] * 3 if block_program else [], grids=[None])
        s = session(backend)
        task = asyncio.create_task(s.solver.verify(s))
        await asyncio.wait_for(backend.blocked.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(backend.cancelled) == (3 if block_program else 1)
        assert len(backend.views) == (0 if block_program else 1)
        assert s.active_request_ids() == ()
    asyncio.run(run())


def test_slow_siblings_do_not_lose_passing_program():
    backend = Backend(programs=[None, IDENTITY, None])
    s = session(backend, cap=0.25)
    result = asyncio.run(s.solver.verify(s))
    assert result.source == "arc_program_search" and json.loads(result.answer) == TEST
    assert len(backend.cancelled) == 2 and not backend.views and not s.active_request_ids()


def test_program_consensus_and_rejection():
    s = session(Backend(programs=[IDENTITY, FLIP, FLIP]))
    result = asyncio.run(s.solver.verify(s))
    assert result.meta["cluster_votes"] == 2 and result.meta["cluster_total_passing"] == 3
    assert json.loads(result.answer) == [row[::-1] for row in TEST]
    s = session(Backend(programs=[IDENTITY, FLIP, "invalid("]),
                data=prompt([([[1]], [[2]])], TEST))
    assert asyncio.run(s.solver.verify(s)) is None


@pytest.mark.parametrize("valid,has_fast", [(1, True), (1, False), (2, True)])
def test_d4_weak_vote_guard(valid, has_fast):
    s = session(Backend(grids=["11\n11"] * valid))
    fast = Candidate(pp.grid_to_official_json(TEST), 0.60, True, "arc_fast_grid", time.monotonic())
    if has_fast:
        s.record_candidate(fast)
    result = asyncio.run(s._run_verify(s.generation_id))
    if valid == 1 and has_fast:
        assert result is None and s.best_candidate() is fast
    else:
        assert s.best_candidate() is result and result.meta["valid_votes"] == valid


def test_hook_cap_and_context_restore():
    async def run():
        async def inspect_budget(s, pairs, x):
            assert 3.5 < ARC_DEADLINE.get() - time.monotonic() <= 4
        s = session(Backend(), cap=12)
        s.solver.program_search_fn = inspect_budget
        s.solver.d4_vote_fn = None
        await s.solver.verify(s)
        assert ARC_DEADLINE.get() == float("inf")
    asyncio.run(run())
