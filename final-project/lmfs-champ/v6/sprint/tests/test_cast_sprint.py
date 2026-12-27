"""CPU-only synthetic tests. Run with sprint/runtime on PYTHONPATH."""
import asyncio
import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from contracts import prompt_protocol as pp
from harness.cast_ensemble import DEFAULT_CAST_TEMPERATURE, score_cast_ensemble
from harness.pk_server import should_request_free_help
from harness.session import QuestionSession
from harness.solvers import CastSolver


NAMES = ["Alpha", "Beta", "Gamma", "Delta", "E", "F", "G", "H", "I"]
PROMPT = "候选名单：" + "、".join(NAMES)
ORDERS = ["123456789", "974812635", "568397241"]
A = (0.90, 0.08, 0.01, 0.01)
B = (0.08, 0.90, 0.01, 0.01)
C = (0.05, 0.05, 0.89, 0.01)
SPLIT = [(0.50, 0.40, 0.08, 0.02)] * 2 + [(0.27, 0.28, 0.43, 0.02)]


class Stub:
    def __init__(self, rows):
        self.rows = rows
        self.orders = []
        self.marked = 0
        self.cancelled = 0

    async def score(self, prompt, ids, image):
        names = pp.parse_cast_candidates(prompt)
        i = len(self.orders)
        self.orders.append("".join(str(NAMES.index(x) + 1) for x in names))
        self.marked += int("Alpha（已排除）" in prompt)
        row = self.rows[i]
        if row is None:
            raise ValueError("synthetic missing order")
        if row == "slow":
            try:
                await asyncio.sleep(30)
            finally:
                self.cancelled += 1
        probs = list(row) + [0.0] * (9 - len(row))
        return SimpleNamespace(probs=[probs[NAMES.index(n)] for n in names])


def fixture(rows, *, duration=10, ensemble=True, **changes):
    state = dict(prompt=PROMPT, image="mock", tiles=[1, 5], phase="answer", kind="cast",
                 team="B", used={"B": 0}, events=[], picked=["B"])
    state.update(changes)
    solver = CastSolver(cast_temperature=DEFAULT_CAST_TEMPERATURE, cast_ensemble=ensemble)
    return QuestionSession("synthetic", "cast", Stub(rows), solver=solver, state=state, deadline_s=duration)


class TestCastSprint(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, V6_BALANCED_CAST="1", V6_CAST_DEBIAS="0", V7_CAST_ALT="0")
        env.start()
        self.addCleanup(env.stop)

    async def test_default_orders_and_temperature(self):
        s = fixture(SPLIT)
        c = await s.solver.fast(s)
        self.assertEqual(s.backend.orders, ORDERS)
        self.assertEqual(c.meta["cast_alt"]["decision"], "off")
        self.assertEqual(c.answer, NAMES[0])
        self.assertAlmostEqual(c.confidence, 1.27 / 3)

        async def logs(prompt, ids, image):
            return SimpleNamespace(logprobs=[math.log(8) * DEFAULT_CAST_TEMPERATURE if n == NAMES[0]
                                              else 0 for n in pp.parse_cast_candidates(prompt)])

        out = await score_cast_ensemble(logs, PROMPT, None)
        self.assertAlmostEqual(out.probs[NAMES[0]], 0.50)
        self.assertEqual(out.valid_orders, 3)

    async def test_partial_is_not_disagreement(self):
        os.environ["V7_CAST_ALT"] = "1"
        for rows, conflict in (([A, None, A], False), ([A, None, B], True)):
            s = fixture(rows)
            c = await s.solver.fast(s)
            s.record_candidate(c)
            self.assertEqual(c.meta["valid_orders"], 2)
            self.assertEqual(c.meta["missing_orders"], 1)
            self.assertEqual(c.meta["disagreement"], conflict)
            self.assertEqual(should_request_free_help(s.state, s), conflict)
            self.assertEqual(c.meta["cast_alt"]["decision"], "partial")
            self.assertEqual(s.backend.orders, ORDERS)

    async def test_exclusion_before_or_after_scoring(self):
        for early in (True, False):
            for ensemble in (True, False):
                s = fixture([(0.70, 0.27, 0.02, 0.01)] * 3, ensemble=ensemble)
                if early:
                    s.exclude_answers([" ALPHA "])
                s.record_candidate(await s.solver.fast(s))
                if not early:
                    s.exclude_answers(["alpha"])
                c = s.best_candidate()
                self.assertEqual(c.answer, NAMES[1])
                self.assertAlmostEqual(c.confidence, 0.90)
                self.assertAlmostEqual(c.meta["margin"], 0.25 / 0.30)
                self.assertEqual(c.meta["label_scores"][NAMES[0]], 0.0)
                self.assertAlmostEqual(sum(c.meta["label_scores"].values()), 1.0)
                self.assertFalse(should_request_free_help(s.state, s))
                self.assertEqual(s.backend.marked, len(s.backend.orders) if early else 0)
                s.exclude_answers(NAMES)
                self.assertIsNone(s.best_candidate())
                self.assertIsNone(await s.solver.fast(s))
                self.assertEqual(len(s.backend.orders), 3 if ensemble else 1)

    async def test_exclusions_arriving_in_flight(self):
        s = fixture([A] * 3)
        task = asyncio.create_task(s.solver.fast(s))
        await asyncio.sleep(0)
        s.exclude_answers(["alpha"])
        c = await task
        self.assertEqual(c.answer, NAMES[1])
        self.assertAlmostEqual(c.confidence, 0.8)

    async def test_no_legal_mass_or_no_valid_order(self):
        for rows in ([(1.0,)] * 3, [None] * 3):
            s = fixture(rows)
            s.exclude_answers(["Alpha"])
            self.assertIsNone(await s.solver.fast(s))

    async def test_extra_orders_protected(self):
        os.environ["V7_CAST_ALT"] = "1"
        for rows, kwargs, decision in (
            ([A] * 3, {}, "protected"),
            ([A, B, A], {}, "protected"),
            (SPLIT, {"duration": 0.60}, "budget"),
            (SPLIT, {"phase": "preview"}, "preview"),
            (SPLIT, {"tiles": [1]}, "preview"),
        ):
            s = fixture(rows, **kwargs)
            c = await s.solver.fast(s)
            self.assertEqual(c.answer, NAMES[0])
            self.assertEqual(c.meta["cast_alt"]["decision"], decision)
            self.assertEqual(s.backend.orders, ORDERS)

    async def test_confirm_previously_third_and_rerank(self):
        os.environ["V7_CAST_ALT"] = "1"
        s = fixture(SPLIT + [C] * 3)
        c = await s.solver.fast(s)
        self.assertEqual(s.backend.orders, ORDERS + [x[::-1] for x in ORDERS])
        self.assertEqual(c.meta["cast_alt"]["decision"], "switched")
        self.assertEqual(c.meta["cast_alt"]["original_rank"], 3)
        self.assertEqual(c.answer, NAMES[2])
        self.assertAlmostEqual(c.confidence, (0.59 + 3 * 0.89) / 6)
        self.assertEqual(c.meta["valid_orders"], 3)
        self.assertEqual(len(c.meta["per_shift_probs"]), 3)
        self.assertEqual(len(c.meta["alt_shift_probs"]), 3)
        self.assertEqual(c.meta["agreement_3way"], 1)
        s.record_candidate(c)
        self.assertEqual((await s.solver.verify(s)).answer, c.answer)
        s.exclude_answers([c.answer])
        self.assertFalse(s.is_excluded(s.best_candidate().answer))
        self.assertEqual(s.best_candidate().meta["label_scores"][c.answer], 0.0)
        self.assertEqual(s.best_candidate().meta["cast_alt"]["decision"], "updated_exclusions")

    async def test_no_blind_switch(self):
        os.environ["V7_CAST_ALT"] = "1"
        for extra, decision in (
            ([B, B, A], "unconfirmed"),
            ([A] * 3, "confirmed"),
            ([B, B, None], "incomplete"),
            ([B, B, (None, 1.0)], "incomplete"),
            ([B, B, (float("nan"), 1.0)], "incomplete"),
            ([B, B, (0.0, 0.5, 0.5)], "unconfirmed"),
            ([(0.01, 0.01, 0.01, 0.97)] * 3, "unconfirmed"),
            ([(0.40, 0.41, 0.18, 0.01)] * 3, "no_joint_support"),
        ):
            s = fixture(SPLIT + extra)
            c = await s.solver.fast(s)
            self.assertEqual(c.answer, NAMES[0])
            self.assertEqual(c.meta["cast_alt"]["decision"], decision)
            self.assertAlmostEqual(c.confidence, 1.27 / 3)

    async def test_opponent_turn_skips_extra(self):
        os.environ["V7_CAST_ALT"] = "1"
        s = fixture(SPLIT)
        s.opponent_active = True
        c = await s.solver.fast(s)
        self.assertEqual(c.meta["cast_alt"]["decision"], "budget")
        self.assertEqual(s.backend.orders, ORDERS)

    async def test_extra_timeout_preserves_base(self):
        os.environ["V7_CAST_ALT"] = "1"
        s = fixture(SPLIT + ["slow"] * 3)
        c = await asyncio.wait_for(s.solver.fast(s), timeout=2.0)
        self.assertEqual(c.answer, NAMES[0])
        self.assertEqual(c.meta["cast_alt"]["decision"], "timeout")
        self.assertEqual(s.backend.cancelled, 3)


if __name__ == "__main__":
    unittest.main()
