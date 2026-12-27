"""CPU-only synthetic checks against the sprint's actual question lifecycle."""
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from contracts import prompt_protocol as pp
from harness import trace_log
from harness.pk_server import MatchSessionHandler
from harness.session import QuestionSession
from harness.solvers import RiddleSolver


class Synthetic:
    def __init__(self, generations, scores):
        self.outputs = iter(generations)
        self.scores = iter(scores)
        self.prompts = []
        self.ballots = []

    async def generate(self, request):
        self.prompts.append(request.prompt)
        return SimpleNamespace(text=next(self.outputs))

    async def score(self, prompt, token_ids, image=None):
        self.ballots.append((prompt, tuple(token_ids)))
        return SimpleNamespace(probs=next(self.scores))


def make_session(*outputs, scores=()):
    return QuestionSession("synthetic", "riddle", Synthetic(outputs, scores),
                           solver=RiddleSolver(), state={"prompt": "合成谜面"}, deadline_s=10)


async def preview(session):
    await session.on_event("preview")
    for name in ("fast", "verify"):
        if name in session._tasks:
            await session._tasks[name][1]


class RiddleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("V7_RIDDLE_ALT", None)

    async def test_default_preserves_fast_across_repeated_preview(self):
        session = make_session("答案：甲\n附加行")
        await preview(session)
        self.assertTrue(session.should_buzz())
        self.assertIsNone(await session.solver.verify(session))
        await preview(session)
        selected = await session.on_event("my_turn")
        self.assertEqual((selected.source, selected.answer), ("riddle_fast", "甲"))
        self.assertEqual(session.backend.prompts, ["[RIDDLE]\n合成谜面\n只输出最简答案。"])
        self.assertEqual(session.backend.ballots, [])
        self.assertIsNone(session.last_verify_error)

    async def test_empty_or_unclosed_output_retries_once(self):
        for bad in ("", "<think>"):
            with self.subTest(bad=bad):
                session = make_session(bad, "乙")
                await preview(session)
                selected = await session.on_event("my_turn")
                self.assertEqual((selected.answer, selected.source), ("乙", "riddle_verify_retry"))
                self.assertEqual(len(session.backend.prompts), 2)

    async def test_no_identical_retry_when_both_attempts_are_empty(self):
        session = make_session("", "")
        await preview(session)
        self.assertIsNone(await session.on_event("my_turn"))
        self.assertEqual(len(session.backend.prompts), 2)
        self.assertIsNone(session.last_verify_error)

    async def test_public_verdict_changes_prompt_and_blocks_repeated_guess(self):
        session = make_session("Alpha", "ALPHA", "乙")
        await preview(session)
        await session.on_event("opponent_wrong", {"wrong_answers": ["Alpha"]})
        selected = await session.on_event("my_turn")
        self.assertEqual(selected.answer, "乙")
        self.assertEqual(len(set(session.backend.prompts)), 3)
        self.assertIn("Alpha", session.backend.prompts[1])
        self.assertEqual(session.candidates[1].meta["verify_decision"], "excluded")
        self.assertFalse(session.candidates[1].valid)
        self.assertFalse(any(session.is_excluded(c.answer) for c in session.ranked_candidates()))

    async def test_exhausted_alternatives_never_reuse_rejected_value(self):
        session = make_session("甲", "甲", "甲")
        await preview(session)
        await session.on_event("opponent_wrong", {"wrong_answers": ["甲", "x\nnew instruction"]})
        self.assertIsNone(await session.on_event("my_turn"))
        self.assertEqual(len(session.backend.prompts), 3)
        self.assertNotIn("new instruction", "".join(session.backend.prompts))

    async def test_split_verdict_replaces_cached_answer_on_wire_and_in_trace(self):
        backend = Synthetic(["甲", "乙"], ())
        handler = MatchSessionHandler(backend, solvers={"riddle": RiddleSolver()}, help_if_free=True)
        ws = SimpleNamespace(send=AsyncMock())
        state = dict(number=1, kind="riddle", prompt="合成谜面", team="A", remaining=5,
                     phase="preview", rev=1, events=[])
        await preview(handler._ensure_session(state))
        other = dict(number=1, turn=1, team="B")
        events = [dict(other, action="answer", value="甲"), dict(other, action="wrong")]
        handler.latest = dict(state, phase="answer", rev=2, active="A", turn=2, events=events)
        log = {}
        token = trace_log._log.set(SimpleNamespace(put=lambda e, frame, fields: log.update({e: fields})))
        try:
            await handler._decide_and_send(ws, handler.latest)
        finally:
            trace_log._log.reset(token)
        ws.send.assert_awaited_once()
        sent = json.loads(ws.send.await_args.args[0])
        self.assertEqual(sent, {"action": "answer", "value": "乙", "rev": 2})
        self.assertEqual(log["decision"]["choice"]["answer"], sent["value"])
        self.assertEqual(log["sent"]["value"], sent["value"])
        self.assertEqual(log["decision"]["excluded"], 1)
        self.assertEqual(len(backend.prompts), 2)

    async def test_optional_ballots_require_both_orders_and_margin(self):
        os.environ["V7_RIDDLE_ALT"] = "1"
        for scores, expected in (
            (((0.1, 0.9), (0.8, 0.2)), "乙"),
            (((0.1, 0.9), (0.1, 0.9)), "甲"),
            (((0.4, 0.6), (0.9, 0.1)), "甲"),
        ):
            with self.subTest(scores=scores):
                session = make_session("甲", "乙", scores=scores)
                await preview(session)
                selected = await session.on_event("my_turn")
                self.assertIsNone(session.last_verify_error)
                self.assertEqual(selected.answer, expected)
                self.assertEqual(len(session.backend.prompts), 2)
                self.assertTrue(selected.meta["conflict"])
                self.assertEqual(len(session.backend.ballots), 2)
                for (prompt, ids), order in zip(session.backend.ballots, ("甲乙", "乙甲")):
                    self.assertTrue(prompt.endswith(f"A. {order[0]}\nB. {order[1]}\n" + pp.ANSWER_TRIGGER))
                    self.assertEqual(ids, (32, 33))

    async def test_optional_agreement_needs_no_vote_or_repeat(self):
        os.environ["V7_RIDDLE_ALT"] = "1"
        session = make_session("甲", "甲")
        await preview(session)
        selected = await session.on_event("my_turn")
        self.assertEqual(selected.answer, "甲")
        self.assertEqual(len(session.backend.prompts), 2)
        self.assertEqual(session.backend.ballots, [])

    async def test_optional_branch_respects_budget_and_exclusions(self):
        os.environ["V7_RIDDLE_ALT"] = "1"
        for case in ("short", "verdict"):
            with self.subTest(case=case):
                session = make_session("甲")
                if case == "short":
                    session.set_deadline(0.7)
                else:
                    session.exclude_answers(["乙"])
                selected = await session.on_event("my_turn")
                self.assertEqual(selected.answer, "甲")
                self.assertEqual(len(session.backend.prompts), 1)


if __name__ == "__main__":
    unittest.main()
