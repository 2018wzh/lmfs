"""Synthetic-only math regressions. Set PYTHONPATH to sprint/runtime."""
import asyncio
import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from harness import math_guard, trace_log
from harness.math_fusion import canonical_ast_signature, parse_math_option_value
from harness.numeric_vote import vote
from harness.session import QuestionSession
from harness.solvers import MathSolver


A, B = ("result=5", 5), ("result=6", 6)
C, D = ("result=2+3", 5), ("result=3+3", 6)


class Fixture:
    """Only predefined inputs and outputs. No model, sandbox process or network."""

    def __init__(self, rows, fast, scores):
        self.rows = dict(rows)
        self.fast = fast
        self.scores = iter(scores)
        self.executed = []
        self.questions = []
        self.requests = []

    async def generate(self, req):
        return SimpleNamespace(text=self.fast)

    async def generate_many(self, requests, **kwargs):
        # A transport returns one entry per request, whether the four CALC
        # perspectives arrive together or one at a time. Preserve slot order.
        start = len(self.requests)
        self.requests.extend(requests)
        outputs = [SimpleNamespace(text=k) for k in self.rows] + [None] * (4 - len(self.rows))
        assert len(self.requests) <= 4
        return outputs[start:len(self.requests)]

    def eval_math_calc(self, code, timeout_s):
        self.executed.append(code)
        return {"status": "done", "result": self.rows[code]}

    async def score(self, prompt, token_ids, image):
        self.questions.append(prompt)
        probs = next(self.scores)
        if isinstance(probs, Exception):
            raise probs
        return SimpleNamespace(probs=probs)


class TestMathGuard(unittest.TestCase):
    def test_guard_follows_result_only(self):
        for source in ("result=5 # int(2) // 3", "note='round(2)'\nresult=5",
                       "unused=round(1.2)\nresult=5", "x=round(1.1)\nx=5\nresult=x",
                       "result=round(5.1)\n2+3"):
            with self.subTest(source=source):
                self.assertFalse(math_guard.is_suspicious_precision_loss(source, "9.5", "5", ""))
        for source in ("x=round(4.8)\nresult=x", "answer=10//2", "5+int(.5)", "math.floor(5.1)"):
            with self.subTest(source=source):
                self.assertTrue(math_guard.is_suspicious_precision_loss(source, "9.5", "5", ""))
                self.assertFalse(math_guard.is_suspicious_precision_loss(source, "9.5", "5", "取整"))

    def test_real_conversion_and_comment(self):
        args = ("12", str(math.degrees(12)), "angle")
        self.assertTrue(math_guard.is_redundant_degrees("result=math.degrees(12)", *args))
        self.assertFalse(math_guard.is_redundant_degrees("result=687.55 # degrees(12)", *args))

    def test_number_boundaries(self):
        self.assertEqual(math_guard.strict_numeric("-.0"), "0")
        self.assertEqual(math_guard.strict_numeric("+.0"), "0")
        self.assertEqual(math_guard.calc_numeric(1e-5), "0.00001")
        self.assertEqual(math_guard.strict_numeric("1e-5"), "")
        self.assertEqual(math_guard.calc_numeric(float("inf")), "")
        self.assertIsNone(parse_math_option_value("(-1)**0.5")[0])


class TestMathSprint(unittest.IsolatedAsyncioTestCase):
    async def solve(self, rows, *, fast="9.5", scores=(), alt=False, excluded=(), use_vote=False):
        fixture = Fixture(rows, fast, scores)
        solver = MathSolver(sandbox=fixture, math_multi_calc=True)
        session = QuestionSession("synthetic", "math", fixture, solver=solver,
                                  state={"prompt": "Synthetic"}, deadline_s=10)
        options = dict(V6_MATH_SINGLE="guard", V6_MATH_VIEWS="1",
                       V6_NUMERIC_VOTE=str(int(use_vote)), V7_MATH_ALT=str(int(alt)))
        with patch.dict(os.environ, options):
            session.record_candidate(await solver.fast(session))
            session.exclude_answers(list(excluded))
            proposal = await solver.verify(session)
            session.record_candidate(proposal, protect_valid=True)
        best = session.best_candidate()
        self.assertEqual(proposal.meta["winner_if_recorded"], best.source)
        self.assertEqual(proposal.meta["proposal_overruled"], proposal.answer != best.answer)
        return fixture, proposal, best

    async def test_comment_order_matches_clean_script(self):
        annotated = ("result=5 # round(1)", 5)
        self.assertEqual(canonical_ast_signature(A[0]), canonical_ast_signature(annotated[0]))
        for rows in ([A, annotated], [annotated, A]):
            with patch.object(trace_log, "emit") as emit:
                fixture, proposal, best = await self.solve(rows)
            self.assertEqual(len(fixture.executed), 1)
            self.assertEqual(proposal.confidence, .72)
            self.assertEqual(best.answer, "5")
            events = [c.kwargs["status"] for c in emit.call_args_list if c.args[0] == "math_branch"]
            self.assertEqual(events, ["valid", "duplicate", "missing", "missing"])

    async def test_tie_labels_preserve_session_priority(self):
        for size, rows in ((1, [A, B]), (2, [A, B, C, D])):
            _, proposal, best = await self.solve(rows)
            self.assertEqual(proposal.meta["verify_decision"], f"split_{size}_{size}_top")
            self.assertTrue(proposal.meta["conflict"])
            self.assertEqual((proposal.confidence, best.confidence), (.55, .70))
            self.assertEqual(best.source, "math_fast")
            _, matched, _ = await self.solve(rows, fast="6")
            self.assertEqual(matched.meta["vote_shape"], f"{size}:{size}")
            self.assertTrue(matched.meta["conflict"])
            # Matching two CALCs still wins the original high-confidence branch.
            decision = "fast_plus_multi_calc_agree" if size == 2 else "split_1_1_keep_fast"
            self.assertEqual(matched.meta["verify_decision"], decision)

    async def test_excluded_fast_does_not_hide_tie(self):
        _, proposal, best = await self.solve([A, B], excluded=("9.5",))
        self.assertIs(proposal, best)
        self.assertEqual(best.answer, "5")

    async def test_conflict_is_independent_of_confidence(self):
        for rows, fast, flag, confidence in (
            ([A, C], "9.5", True, .85),
            ([A, C], "5", False, .95),
            ([A, B, C], "5", True, .95),
            ([A, C, ("result=10/2", 5)], "9.5", True, .92),
        ):
            fixture, proposal, best = await self.solve(rows, fast=fast, use_vote=confidence >= .92)
            self.assertEqual(proposal.meta["conflict"], flag)
            self.assertEqual(best.confidence, confidence)
            self.assertFalse(fixture.questions)

    async def test_rejected_calcs_and_invalid_fast(self):
        _, proposal, best = await self.solve([("result=round(4.8)", 5)])
        self.assertTrue(proposal.meta["retryable"])
        self.assertEqual(best.source, "math_fast")
        _, proposal, best = await self.solve([A], fast="invalid")
        self.assertFalse(proposal.meta["conflict"])
        self.assertIs(best, proposal)

    async def test_optional_structured_view_has_no_extra_request(self):
        with patch.dict(os.environ, V7_MATH_MAIN224="0"):
            normal, _, _ = await self.solve([A])
            alternate, _, _ = await self.solve([A], alt=True)
        for fixture in (normal, alternate):
            self.assertEqual([(r.temperature, r.max_tokens) for r in fixture.requests],
                             [(t, 160) for t in (0., .2, .4, .6)])
        self.assertEqual([a.prompt == b.prompt for a, b in zip(normal.requests, alternate.requests)],
                         [True, True, True, False])

    async def test_only_greedy_view_can_use_longer_cap(self):
        with patch.dict(os.environ, V7_MATH_MAIN224="1"):
            fixture, _, _ = await self.solve([A, B, C, D])
        caps = [224, 160, 160, 160] if os.getenv("V7_MATH_TAIL") == "1" else [160] * 4
        self.assertEqual([(r.temperature,r.max_tokens) for r in fixture.requests],
                         list(zip([0., .2, .4, .6],caps)))

    async def test_vote_true_reverse_and_threshold(self):
        fixture, proposal, best = await self.solve(
            [A], scores=((.40, .60, 0, 0), (0, 0, .60, .40)), use_vote=True)
        self.assertEqual(len(fixture.questions), 2)
        self.assertIn("A. 9.5\nB. 5", fixture.questions[0])
        self.assertIn("C. 5\nD. 9.5", fixture.questions[1])
        self.assertEqual(proposal.meta["verify_decision"], "choice_crosscheck")
        self.assertEqual((best.answer, best.confidence), ("5", .78))
        self.assertTrue(best.meta["conflict"])

    async def test_vote_can_resolve_tie_without_lifting_all_ties(self):
        _, proposal, best = await self.solve(
            [A, B], scores=((0, 0, 1, 0), (0, 1, 0, 0)), use_vote=True)
        self.assertEqual(proposal.meta["pre_vote_decision"], "split_1_1_top")
        self.assertEqual(best.answer, "6")
        self.assertEqual(best.confidence, .78)

    async def test_disagreement_invalid_scores_and_timeout_keep_baseline(self):
        for reverse in ((0, 1, 0, 0), (.1, .1, .55, .25), (0, 0, math.nan, 0),
                        (0, 0, .9), asyncio.TimeoutError()):
            _, proposal, best = await self.solve(
                [A], scores=((0, 1, 0, 0), reverse), use_vote=True)
            self.assertEqual(proposal.meta["pre_vote_decision"], proposal.meta["verify_decision"])
            self.assertEqual(best.confidence, .72)

    async def test_stale_vote_cannot_override(self):
        session = QuestionSession("synthetic", "math", None, deadline_s=10)
        baseline = dict(conflict=True, numeric_evidence=[dict(value="5"), dict(value="6")])
        scores = iter([(1., 0., 0., 0.), (0., 0., 0., 1.)])

        async def stale(*args):
            session.generation_id = "replaced"
            return SimpleNamespace(probs=next(scores))

        session.call_score = stale
        self.assertIs(await vote(session, baseline), baseline)


if __name__ == "__main__":
    unittest.main()
