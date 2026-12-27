"""Synthetic prompts and a fake student. Does not access a dataset or service."""
import asyncio
from copy import deepcopy
import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness import fact_calc as fc
from harness.session import QuestionSession


ANGLE = "Three adjacent angles make a straight line. Find x in degrees."
AREA = "In a 2 by 3 grid of squares, what percentage of the grid is blue?"
STACK = "Each cell gives the height of a stack of unit cubes. How many cubes are there altogether?"
PATH = ("From top left to bottom right move one cell right or down. "
        "Including both endpoints, find the largest possible sum.")
IMAGE = b"fake image"


class FakeStudent:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []
        self.cancelled = []

    async def generate(self, request):
        self.requests.append(request)
        reply = next(self.responses)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            return await reply()
        if isinstance(reply, str):
            return SimpleNamespace(text=reply, finish_reason="stop")
        return reply

    async def cancel(self, rid):
        self.cancelled.append(rid)


def fixture(prompt, responses=(), evidence=()):
    backend = FakeStudent(responses)
    session = QuestionSession("unrelated-id", "math", backend, deadline_s=10,
                              state={"image": IMAGE, "prompt": prompt})
    baseline = dict(chosen="77345", valid=True, confidence=.55, conflict=True,
                    source="split_1_1_top", clusters=[], numeric_evidence=list(evidence))
    return session, baseline


class TestTask(unittest.TestCase):
    def test_semantic_guards(self):
        for p in [
            "Three adjacent angles of a triangle. Find x in degrees.",
            "Three adjacent angles make a straight line. What is x + 5?",
            "Find the percentage of the population that chose blue.",
            AREA.replace("blue?", "not blue?"),
            AREA + " Round to a whole number.",
            AREA + " There are 4 rows and 5 columns.",
            AREA.replace("2 by 3", "120 by 120"),
            STACK.replace("cubes are there", "cubes are visible"),
            PATH.replace("one cell ", ""),
            PATH.replace("Including both endpoints,", ""),
            PATH.replace("bottom right", "middle row"),
            PATH.replace("right or down", "right or diagonally down"),
            PATH.replace("largest possible sum", "largest possible sum and minimum sum"),
            PATH + " Avoid the blocked squares.",
            "", None,
        ]:
            with self.subTest(prompt=p):
                self.assertIsNone(fc.classify(p))

    def test_bilingual_and_shape(self):
        for p, kind in [
            (ANGLE, "angle"), (AREA, "percent"), (STACK, "stack"), (PATH, "max_path"),
            (PATH.replace("largest", "smallest"), "min_path"),
            ("三个相邻角组成一个平角，求x的度数。", "angle"),
            ("3行4列的方格中蓝色占百分之几？", "percent"),
            ("每格是单位立方体堆高，一共有多少个立方体？", "stack"),
            ("从左上角到右下角，每次向右或向下一格，含起点和终点，求最小路径和。", "min_path"),
        ]:
            self.assertEqual(fc.classify(p).kind, kind)
        self.assertEqual(fc.classify(AREA).shape, (2, 3))
        self.assertEqual(fc.classify(ANGLE).limit(), 16)
        self.assertLess(fc.classify(AREA).limit(), fc.classify(AREA.replace("2 by 3", "7 by 8")).limit())
        self.assertLessEqual(fc.classify(PATH).limit(), 160)


class TestFactCalc(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, V7_MATH_FACTS="1")
        env.start()
        self.addCleanup(env.stop)

    async def test_disabled_protected_and_no_image(self):
        for case in ("disabled", "strong", "consensus", "fast_agrees", "no_image", "hint", "short"):
            s, res = fixture(ANGLE)
            if case == "strong":
                res["confidence"] = .85
            if case == "consensus":
                res["source"] = "multi_calc_consensus"
            if case == "fast_agrees":
                res["clusters"] = [{"has_fast": True, "distinct_asts": 2}]
            if case == "no_image":
                s.state["image"] = None
            if case == "hint":
                s.state["hint"] = "multiple choice"
            if case == "short":
                s.set_deadline(.35)
            with patch.dict(os.environ, V7_MATH_FACTS="0" if case == "disabled" else "1"):
                self.assertIs(await fc.propose(s,res), res)
                self.assertEqual(s.backend.requests, [])

    async def test_one_read_matches_eligible_numeric_candidate(self):
        s, res = fixture(ANGLE, ["[30,50]"], [dict(source="CALC2", value="100.0", guard_flag=None)])
        frozen = deepcopy(res)
        with patch.object(fc.trace_log, "emit") as trace:
            out = await fc.propose(s, res)
        self.assertEqual(res, frozen)
        self.assertEqual((out["source"], out["chosen"]), ("facts_candidate", "100"))
        self.assertTrue(out["facts_verified"] and out["conflict"])
        self.assertEqual(out["numeric_evidence"], res["numeric_evidence"])
        self.assertEqual(len(s.backend.requests), 1)
        r = s.backend.requests[0]
        self.assertIs(r.image, IMAGE)
        self.assertNotIn(res["chosen"], r.prompt)
        self.assertNotIn(s.question_id, r.prompt)
        self.assertEqual(trace.call_args.args, ("math_facts",))
        self.assertEqual(trace.call_args.kwargs["calls"], 1)

    async def test_independent_readback(self):
        for p, first, second, answer in [
            (ANGLE, "[30,50]", "[50,30]", "100"),
            (AREA, "[[0,1,0],[1,0,1]]", "[[0,1],[1,0],[0,1]]", "50"),
            (STACK, "[[3,7,12],[0,5,1]]", "[[3,0],[7,5],[12,1]]", "28"),
            (PATH, "[[3,7,12],[0,5,1]]", "[[3,0],[7,5],[12,1]]", "23"),
            (PATH.replace("largest", "smallest"), "[[3,7,12],[0,5,1]]", "[[3,0],[7,5],[12,1]]", "9"),
        ]:
            with self.subTest(prompt=p):
                s,res = fixture(p, [first,second], [dict(source="CALC2",value=answer,guard_flag="reject")])
                out = await fc.propose(s,res)
                self.assertEqual((out["source"],out["chosen"]), ("facts_readback",answer))
                self.assertEqual(len(s.backend.requests), 2)
                self.assertNotEqual(s.backend.requests[0].prompt, s.backend.requests[1].prompt)

    async def test_same_sum_different_cells_abstains(self):
        s,res = fixture(STACK, ["[[1,2],[3,4]]", "[[1,2],[3,4]]"])
        self.assertIs(await fc.propose(s,res), res)
        self.assertEqual(len(s.backend.requests), 2)

    async def test_malformed_truncated_and_nonterminating(self):
        for p, reply in [
            (ANGLE, "[0,43]"), (ANGLE, "[1,2,3]"), (ANGLE, "[90,90]"),
            (AREA, "[[0,0,0],[1,0,0]]"), (AREA, "[[0,0,1],[1,0,2]]"),
            (AREA, "[[1,1],[1,0]]"), (AREA, "[[1,1,true],[1,0,0]]"),
            (STACK, "[[0.0,1],[1,0]]"), (STACK, "[[1,1],[1]]"), (STACK, "[[0,-1],[1,0]]"),
            (STACK, "data=[[1,0],[0,1]]"), (PATH, "[[0,100],[9,9]]"),
            (ANGLE, SimpleNamespace(text="[10,20]",finish_reason="length")),
            (ANGLE, TimeoutError()), (ANGLE, RuntimeError("test failure")),
        ]:
            with self.subTest(prompt=p, reply=reply):
                s,res = fixture(p,[reply])
                self.assertIs(await fc.propose(s,res), res)
                self.assertEqual(len(s.backend.requests), 1)

    async def test_exclusion_and_generation_change(self):
        s,res = fixture(ANGLE, ["[30,50]"], [dict(source="FAST",value="100")])
        s.exclude_answers(["100"])
        self.assertIs(await fc.propose(s,res), res)

        async def stale():
            s.generation_id = "new"
            return SimpleNamespace(text="[30,50]",finish_reason="stop")

        s,res = fixture(ANGLE, [stale], [dict(source="FAST",value="100")])
        self.assertIs(await fc.propose(s,res), res)

    async def test_timeout_cancels_backend_and_releases_id(self):
        async def slow():
            await asyncio.sleep(4)

        s,res = fixture(ANGLE, [slow])
        s.set_deadline(.65)
        start = time.monotonic()
        self.assertIs(await fc.propose(s,res),res)
        self.assertLess(time.monotonic()-start,1.2)
        self.assertEqual(s.backend.cancelled, [s.backend.requests[0].request_id])
        self.assertEqual(s.active_request_ids(), ())


if __name__ == "__main__":
    unittest.main()
