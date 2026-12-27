"""Synthetic CPU regression tests using the runtime sandbox and a fixed backend."""
import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from harness.code_codet import _normalize_matrix_result, run_codet
from harness.sandbox import SandboxPool
from harness.session import QuestionSession
from harness.solvers import CodeSolver


PROMPT = "Return the input integer unchanged.\ndef f(x):"
GOOD = "assert f(-1) == -1\nassert f(0) == 0\nassert f(1) == 1"
EXTRA = "assert f(-2) == -2"
BAD = "assert f(-1) == 1"


def program(expr):
    return f"def f(x):\n    return {expr}"


IDENTITY, ABS, A, B = map(program, ("x", "abs(x)", "20", "30"))
BASE = (IDENTITY, ABS, A, B, A, B)


class FixedBackend:
    def __init__(self, fast, codes, tests):
        self.fast = fast
        self.batch = [*codes, *tests, *([""] * (3 - len(tests)))]
        self.requests = []

    async def generate(self, request):
        self.requests.append(1)
        return SimpleNamespace(text=self.fast, finish_reason="stop")

    async def generate_many(self, requests, **kwargs):
        self.requests.append(len(requests))
        return [SimpleNamespace(text=t) if t is not None else None for t in self.batch]


class CodeSprint(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = SandboxPool(2)
        cls.addClassCleanup(cls.pool.close)

    async def run_batch(self, tests, codes=BASE, *, public=(), alt=False, **kwargs):
        async def generate(specs):
            self.assertEqual(len(specs), 9)
            return [*codes, *tests, *([""] * (3 - len(tests)))]

        async def verify(candidates, lines, **limits):
            return await asyncio.to_thread(self.pool.verify_code_matrix, candidates, lines, **limits)

        with patch.dict(os.environ, V7_CODE_ALT="1" if alt else "0"):
            return await run_codet(PROMPT, public, generate, verify, enable_repair=False, **kwargs)

    def test_matrix_flags_never_derived_from_counts(self):
        cases = [{"passed": True}, {"passed": False}]
        expected = [{"results": cases, "crash": False}]
        self.assertEqual(_normalize_matrix_result([{"passed": 1, "cases": cases}], 1, 2), expected)
        self.assertEqual(_normalize_matrix_result({"results": expected}, 1, 2), expected)
        for row in (None, {"passed": 1}, {"passed": True}, {"cases": cases[:1]},
                    {"cases": [{"passed": 1}] * 2}, {"cases": cases, "status": "timeout"}):
            self.assertEqual(_normalize_matrix_result([row], 1, 2), [{"results": [], "crash": True}])

    async def test_duplicates_across_batches_and_keyword_calls(self):
        result = await self.run_batch([BAD, BAD, "assert 1 == f(x=-1)"])
        self.assertFalse(result.replaced_c0)
        self.assertEqual(result.tests_used["bronze"], 1)
        self.assertEqual(result.diagnostics["dropped_counts"]["duplicate_input"], 2)

    async def test_conflict_abstains_in_any_order_even_with_a_third_vote(self):
        for pair in ((BAD, GOOD), (GOOD, BAD)):
            result = await self.run_batch([*pair, BAD])
            self.assertEqual(result.tests_used["bronze"], 2)
            self.assertEqual(result.diagnostics["dropped_counts"]["conflicting_expected"], 3)
            self.assertFalse(result.replaced_c0)

    async def test_public_test_wins_over_generated_conflict(self):
        result = await self.run_batch([BAD], public=["assert -1 == f(-1)"])
        self.assertEqual(result.tests_used, {"gold": 1, "silver": 0, "bronze": 0})
        self.assertFalse(result.replaced_c0)

    async def test_no_generation_after_budget_expires(self):
        async def forbidden(*args, **kwargs):
            self.fail("The expired request should have kept its incumbent.")

        result = await run_codet(PROMPT, [], forbidden, forbidden, incumbent=IDENTITY, budget_s=0)
        self.assertEqual(result.code, IDENTITY)
        self.assertTrue(result.diagnostics["retryable"])
        self.assertEqual(result.replace_reason, "budget_exhausted")

    async def test_public_repair_requires_valid_case_flags(self):
        for broken in (False, True):
            async def generate(specs):
                if len(specs) == 1:
                    return [IDENTITY]
                return [ABS] * 6 + [""] * 3

            async def verify(candidates, lines, **limits):
                if broken and candidates == [IDENTITY]:
                    return [{"passed": 1}]
                return await asyncio.to_thread(self.pool.verify_code_matrix, candidates, lines, **limits)

            result = await run_codet(PROMPT, [EXTRA], generate, verify)
            self.assertEqual(result.repaired, not broken)
            self.assertEqual(result.code, ABS if broken else IDENTITY)
            self.assertEqual(result.diagnostics["retryable"], broken)

    async def test_ast_clones_have_one_vote(self):
        result = await self.run_batch([GOOD], (IDENTITY, ABS, A, B, ABS, ABS))
        self.assertEqual(result.code, IDENTITY)
        self.assertEqual(result.diagnostics["duplicate_asts"], 2)
        self.assertEqual(result.clusters[1]["size"], 1)
        self.assertEqual(result.clusters[1]["score"], 2)

    async def test_distinct_programs_cannot_override_with_fewer_passes_or_one_win(self):
        wrong = (ABS, program("abs(x)+0"), program("abs(x)*1"), program("abs(x)//1"))
        result = await self.run_batch([GOOD], (IDENTITY, *wrong, B))
        self.assertEqual(result.replace_reason, "pass_set_regression")
        self.assertEqual(result.code, IDENTITY)
        for alt in (False, True):
            result = await self.run_batch([BAD], (IDENTITY, *wrong, B), alt=alt)
            self.assertFalse(result.replaced_c0)

    async def test_alt_can_rescue_a_minority_only_with_two_extra_passes(self):
        codes = (ABS, program("abs(x)+0"), program("abs(x)*1"), program("abs(x)//1"), A, IDENTITY)
        tests = [GOOD, EXTRA, "assert f(2) == 2"]
        normal = await self.run_batch(tests, codes)
        alternate = await self.run_batch(tests, codes, alt=True)
        self.assertEqual(normal.code, ABS)
        self.assertEqual(normal.clusters, alternate.clusters)
        self.assertEqual(alternate.code, IDENTITY)
        self.assertEqual(alternate.replace_reason, "discriminating_tests_2")

    async def preview(self, fast, codes, tests):
        backend = FixedBackend(fast, codes, tests)
        solver = CodeSolver(sandbox=self.pool, code_codet=True)
        session = QuestionSession("synthetic", "code", backend, solver=solver,
                                  state={"prompt": PROMPT}, deadline_s=30)
        await session.on_event("preview", {})
        await session._await_fast_if_needed()
        pending = session._tasks.get("verify")
        if pending:
            await pending[1]
        self.assertIsNone(session.last_verify_error)
        self.assertEqual(backend.requests, [1, 9])
        return session, backend

    async def test_completed_keep_seals_preview_and_preserves_fast(self):
        session, backend = await self.preview(IDENTITY, BASE, [GOOD])
        self.assertTrue(session.verified())
        chosen = await session.on_event("my_turn", {"remaining": 20})
        self.assertEqual(backend.requests, [1, 9])
        self.assertEqual((chosen.answer, chosen.source, chosen.confidence), (IDENTITY, "code_fast", 0.72))
        self.assertFalse(chosen.meta["replaced_c0"])
        self.assertFalse(chosen.meta["retryable"])

    async def test_generated_c0_can_replace_a_different_fast_only_with_evidence(self):
        for tests, expected in (([GOOD], ABS), ([GOOD, EXTRA], IDENTITY)):
            session, _ = await self.preview(ABS, BASE, tests)
            best = session.best_candidate()
            self.assertEqual(best.answer, expected)
            self.assertEqual(best.meta["diagnostics"]["protected_source"], "C1")
            self.assertEqual(best.meta["candidates_count"], 4)
            self.assertTrue(session.verified())

    async def test_distinct_fast_gets_a_matrix_row_but_no_new_generation(self):
        session, _ = await self.preview(program("abs(x)+0"), BASE, [GOOD, EXTRA])
        chosen = session.best_candidate()
        self.assertEqual(chosen.meta["diagnostics"]["protected_source"], "FAST")
        self.assertEqual(chosen.meta["candidates_count"], 5)
        self.assertEqual(chosen.answer, IDENTITY)
        self.assertEqual(chosen.source, "code_codet_C0")

    async def test_partial_preview_allows_retry(self):
        session, backend = await self.preview(ABS, BASE, [GOOD, EXTRA, None])
        self.assertTrue(session.best_candidate().meta["retryable"])
        self.assertFalse(session.verified())
        backend.batch[-1] = ""
        best = await session.on_event("my_turn", {"remaining": 20})
        self.assertEqual(backend.requests, [1, 9, 9])
        self.assertEqual(best.answer, IDENTITY)
        self.assertFalse(best.meta["retryable"])

    async def test_incomplete_matrix_preserves_incumbent(self):
        with patch.object(self.pool, "verify_code_matrix", return_value=[{"passed": 3}] * 4):
            session, _ = await self.preview(ABS, BASE, [GOOD, EXTRA])
        self.assertFalse(session.verified())
        self.assertEqual(session.best_candidate().answer, ABS)
        self.assertEqual(session.best_candidate().meta["replace_reason"], "incomplete_verification")


if __name__ == "__main__":
    unittest.main()
