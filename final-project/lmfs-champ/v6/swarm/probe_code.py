"""CPU-only CodeT counterexamples. Put the unpacked runtime on PYTHONPATH."""
import asyncio
import json
from types import SimpleNamespace

from harness.session import QuestionSession
from harness.solvers import CodeSolver


def source(expr):
    return f"def f(x):\n    return {expr}"


IDENTITY, ABS, A, B = map(source, ("x", "abs(x)", "20", "30"))
# Both batches contain the same four distinct programs.
BASE = (IDENTITY, ABS, A, B, A, B)
CLONES = (IDENTITY, ABS, A, B, ABS, ABS)
BAD = "assert f(-1) == 1"
GOOD = "\n".join(f"assert f({x}) == {x}" for x in (-1, 0, 1))
GOOD_EXTRA = GOOD + "\nassert f(-2) == -2"
CASES = {f"assert f({x}) == {x}": (x, x) for x in (-2, -1, 0, 1)}
CASES[BAD] = (-1, 1)


class Fixture:
    """Supply fixed completions and compute per-case results without executing source."""

    def __init__(self, fast, codes, tests):
        self.fast = fast
        self.batch = (*codes, *tests, *([""] * (3 - len(tests))))
        self.requests = []
        self.c0_passed = []
        self.tests_seen = []

    async def generate(self, request):
        assert request.max_tokens == 384
        self.requests.append(1)
        return SimpleNamespace(text=self.fast, finish_reason="stop")

    async def generate_many(self, requests, **kwargs):
        assert len(requests) == len(self.batch) == 9
        assert requests[0].max_tokens == 512
        self.requests.append(len(requests))
        return [SimpleNamespace(text=text) for text in self.batch]

    def verify_code_matrix(self, codes, tests, **kwargs):
        functions = {IDENTITY: lambda x: x, ABS: abs, A: lambda x: 20, B: lambda x: 30}
        assert tuple(codes) == tuple(functions)
        self.tests_seen.append(len(tests))
        rows = []
        for fn in functions.values():
            cases = []
            for test in tests:
                x, expected = CASES[test]
                passed = fn(x) == expected
                cases.append(dict(passed=passed, error="" if passed else "AssertionError"))
            rows.append(dict(status="done", cases=cases))
        self.c0_passed.append(sum(c["passed"] for c in rows[0]["cases"]))
        return rows


async def trial(tests, *, codes=BASE, fast=IDENTITY, preview=False):
    fixture = Fixture(fast, codes, tests)
    solver = CodeSolver(sandbox=fixture, code_codet=True)
    session = QuestionSession(
        "synthetic", "code", fixture, solver=solver, deadline_s=30,
        state={"prompt": "Return the input integer unchanged.\ndef f(x):"},
    )
    if preview:
        await session.on_event("preview", {})
        await session._await_fast_if_needed()
        pending = session._tasks.get("verify")
        if pending:
            await pending[1]
        assert session.last_verify_error is None
        selected = await session.on_event("my_turn", {"remaining": 20})
        assert session.last_verify_error is None
    else:
        session.record_candidate(await solver.fast(session))
        session.record_candidate(await solver.verify(session), protect_valid=True)
        selected = session.best_candidate()
        assert fixture.requests == [1, 9]
    assert selected and selected.valid
    return selected, fixture


async def main():
    once, one = await trial([BAD])
    twice, two = await trial([BAD, BAD])
    assert once.answer == IDENTITY and twice.answer == ABS
    assert one.tests_seen == [1] and two.tests_seen == [2]
    assert twice.meta["replace_reason"] == "discriminating_tests_2"

    control, _ = await trial([GOOD])
    cloned, _ = await trial([GOOD], codes=CLONES)
    assert control.answer == IDENTITY and cloned.answer == ABS
    assert cloned.meta["replace_reason"] == "consensus_cluster_higher_score"
    winner, incumbent = cloned.meta["clusters"][:2]
    assert incumbent["contains_c0"] and incumbent["bronze_pass"] == 3
    assert winner["bronze_pass"] == 2 and winner["size"] == 3 and len(winner["members"]) == 1
    assert winner["score"] > incumbent["score"]

    mismatch, diff = await trial([GOOD_EXTRA], fast=ABS)
    assert diff.c0_passed == [4] and mismatch.source == "code_fast" and mismatch.answer == ABS
    kept, unchanged = await trial([GOOD], preview=True)
    switched, changed = await trial([GOOD], codes=CLONES, preview=True)
    assert kept.answer == IDENTITY and unchanged.requests == [1, 9, 9]
    assert switched.answer == ABS and changed.requests == [1, 9]

    print(json.dumps({
        "scope": "synthetic_cpu", "model_calls": 0, "trials": 7,
        "duplicate_test": {"one_batch_kept": True, "two_batches_switched": True},
        "duplicate_ast": {"c0_passed": 3, "winner_passed": 2, "winner_unique_ast": 1,
                          "winner_copies": 3, "scores": [incumbent["score"], winner["score"]]},
        "fast_mismatch": {"c0_passed": 4, "fast_retained": True},
        "completed_preview_requests": {"kept": unchanged.requests, "switched": changed.requests},
    }, separators=(",", ":")))


if __name__ == "__main__":
    asyncio.run(main())
