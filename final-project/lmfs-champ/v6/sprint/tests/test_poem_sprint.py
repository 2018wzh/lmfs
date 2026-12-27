"""CPU-only synthetic checks for the sprint poem solver."""

import os
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from contracts import prompt_protocol as pp
from harness import trace_log
from harness.poem_anchor import align, hints, interior_hint, matching_fills, recall_prompt
from harness.session import QuestionSession
from harness.solvers import PoemSolver
from harness.verse_title import full_prompt, infer_title
from serving.backend import GenerationResult


VISIBLE = "青红蓝绿"
A, B, C, D = "甲乙丙丁", "东西南北", "春夏秋冬", "金木水火"
PRE, POST = "____" + VISIBLE, VISIBLE + "____"
LONG = PRE + A + B + C + D
NAME = "甲·乙·丙"


class SyntheticBackend:
    tokenizer = None

    def __init__(self, prompt, fast="", forward="", repairs=("", "", "")):
        self.direct = pp.build_poem_prompt(prompt)
        self.generations = iter((fast, forward))
        self.repairs = dict(zip((.25, .45, .65), repairs))
        self.replies = {}
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        if request.prompt == self.direct:
            text = next(self.generations, "")
        elif request.prompt.startswith(self.direct):
            text = self.repairs[request.temperature]
        else:
            text = self.replies.get(request.prompt, "")
        if isinstance(text, Exception):
            raise text
        return GenerationResult(request.request_id, text, (), "stop", None, 0.0)

    async def generate_many(self, requests, *, deadline, max_inflight):
        return [await self.generate(request) for request in requests]

    async def score_continuation(self, prompts, continuations, image=None):
        score = -1.0 if continuations[0] == A else -10.0
        return SimpleNamespace(sequences=[SimpleNamespace(total_logprob=score)])


class TestPoemSprint(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, V6_VERSE_MODE="title", V6_POEM_WIDTH="3",
                         V6_POEM_EARLY="0", V6_POEM_REVERSE="1", V7_POEM_ALT="0")
        env.start()
        self.addCleanup(env.stop)

    def fixture(self, prompt=PRE, **kwargs):
        self.backend = SyntheticBackend(prompt, **kwargs)
        self.solver = PoemSolver()
        self.session = QuestionSession("synthetic", "poem", self.backend, solver=self.solver,
                                       state={"prompt": prompt}, deadline_s=10)

    async def run_case(self):
        fast = await self.solver.fast(self.session)
        self.session.record_candidate(fast)
        verified = await self.solver.verify(self.session)
        self.session.record_candidate(verified)
        return self.session.best_candidate()

    def test_strict_windows(self):
        self.assertEqual(align(PRE, (B + VISIBLE) * 2), B)
        self.assertEqual(matching_fills(PRE, A + VISIBLE + B + VISIBLE), {A, B})
        for reply in (A, A + C, A + VISIBLE[:-1], A + VISIBLE + B + VISIBLE):
            self.assertIsNone(align(PRE, reply))
        self.assertIsNone(align("____", A))
        self.assertIsNone(align("____" + VISIBLE[:3], A + VISIBLE[:3]))
        self.assertEqual(align("＿_青红，蓝绿__。", A[:2] + VISIBLE + A[2:]), A)

    async def test_overlong_fast_aligns_both_directions(self):
        for prompt, reply in ((PRE, A + VISIBLE), (POST, VISIBLE + A)):
            self.fixture(prompt, fast="答案：" + reply)
            fast = await self.solver.fast(self.session)
            self.assertTrue(fast.valid and fast.meta["repaired"])
            self.assertEqual(fast.meta["missing_chars"], A)
            self.assertEqual(fast.answer, pp.reconstruct_poem(prompt, A))

    async def test_overlong_fast_does_not_crop(self):
        for reply in (A + C, A + VISIBLE + B + VISIBLE, A[:-1]):
            self.fixture(fast=reply)
            self.assertFalse((await self.solver.fast(self.session)).valid)

    async def test_forward_and_repair_echoes(self):
        for reply in ("答案：" + A, A + VISIBLE):
            self.fixture(forward=reply)
            self.assertEqual((await self.run_case()).meta["missing_chars"], A)
        self.fixture(repairs=(A + VISIBLE, "", ""))
        self.assertEqual((await self.run_case()).meta["missing_chars"], A)
        self.fixture(repairs=(A + VISIBLE, B, RuntimeError("unsupported grammar")))
        self.assertEqual((await self.run_case()).meta["missing_chars"], B)

    async def test_protect_valid_fast_and_exclusions(self):
        self.fixture(POST, fast=A, forward=VISIBLE + B)
        self.assertEqual((await self.run_case()).meta["missing_chars"], A)
        self.assertEqual(len(self.backend.requests), 1)
        self.fixture(fast=A, forward=B + VISIBLE)
        self.assertEqual((await self.run_case()).meta["missing_chars"], A)
        self.fixture(fast=A + VISIBLE, forward=A + VISIBLE, repairs=(A, A, A))
        self.session.exclude_answers([A + VISIBLE])
        self.assertIsNone(await self.run_case())

    async def test_fast_echo_yields_to_original_exact_candidate(self):
        for prompt, echoed in ((PRE, A + VISIBLE), (POST, VISIBLE + A)):
            self.fixture(prompt, fast=echoed, forward=B)
            self.assertEqual((await self.run_case()).meta["missing_chars"], B)

    async def test_ambiguity_needs_unique_cross_route_intersection(self):
        left = A + VISIBLE + B + VISIBLE
        for right, expected in ((B + VISIBLE + C + VISIBLE, B), (left, None),
                                (D + VISIBLE + C + VISIBLE, None)):
            self.fixture()
            self.backend.replies.update({recall_prompt(VISIBLE): left, infer_title(VISIBLE): NAME,
                                         full_prompt(NAME): right})
            result = await self.run_case()
            if expected:
                self.assertEqual(result.meta["origins"], {expected: ["intersection"]})
            else:
                self.assertIsNone(result)

    async def test_one_route_or_split_route_cannot_override_score(self):
        first, second = hints(LONG)[:2]
        for anchor2, title, expected in ((B, "", A), (C, B, A), (B, B, B)):
            self.fixture(LONG, fast=A)
            self.backend.tokenizer = object()
            self.backend.replies.update({
                recall_prompt(first): B + LONG[4:],
                recall_prompt(second): anchor2 + LONG[4:],
                infer_title(first): "答案：《" + NAME + "》" if title else "",
                full_prompt(NAME): title + LONG[4:],
            })
            result = await self.run_case()
            self.assertGreater(result.meta["scores"][A], result.meta["scores"][B])
            self.assertEqual(result.meta["missing_chars"], expected)

    async def test_one_constrained_slot_and_failure_trace(self):
        self.fixture(repairs=("", "", A))
        self.assertEqual((await self.run_case()).meta["missing_chars"], A)
        patterns = [r.regex for r in self.backend.requests if r.regex]
        self.assertEqual(len(patterns), 1)
        self.assertTrue(re.fullmatch(patterns[0], "甲乙\u3400\U00020000"))
        for invalid in (A[:-1], A + B, "甲乙丙！"):
            self.assertIsNone(re.fullmatch(patterns[0], invalid))
        self.fixture()
        with patch.object(trace_log, "emit") as record:
            self.assertIsNone(await self.run_case())
            failures = [call.args[0] for call in record.call_args_list
                        if call.kwargs.get("outcome") == "no_candidate"]
        self.assertEqual(failures, ["poem_recall", "poem_repair"])

    async def test_alt_is_bounded_and_opt_in(self):
        base = hints(LONG)[:2]
        alt = interior_hint(LONG, base)
        self.assertTrue(alt and alt in LONG and alt not in base)
        for enabled, remaining, second in (("0", 3000, base[1]), ("1", 3000, alt), ("1", 500, base[1])):
            os.environ["V7_POEM_ALT"] = enabled
            self.fixture(LONG, fast=A)
            self.session.safe_remaining_ms = lambda: remaining
            await self.run_case()
            prompts = [r.prompt for r in self.backend.requests]
            self.assertEqual(len(prompts), 6)
            self.assertIn(recall_prompt(second), prompts)
            self.assertIn(infer_title(base[1]), prompts)
        self.fixture(LONG)
        self.session.safe_remaining_ms = lambda: 100
        await self.run_case()
        self.assertEqual(len(self.backend.requests), 4)
        self.assertFalse(any(r.regex for r in self.backend.requests))
        self.fixture(LONG)
        self.session.safe_remaining_ms = lambda: 40
        await self.run_case()
        self.assertEqual(len(self.backend.requests), 1)


if __name__ == "__main__":
    unittest.main()
