"""Synthetic snapshots only. Run with sprint/runtime first on PYTHONPATH."""
import asyncio
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from harness.pk_server import MatchSessionHandler, _extract_opponent_wrong_answers
from harness.session import Candidate, QuestionSession


def cand(text, conf=.9, **meta):
    return Candidate(text, conf, True, "stub", time.monotonic(), meta)


def wrong(text, team="A", number=1, turn=1):
    common = dict(team=team, number=number, turn=turn)
    return [dict(common, action="answer", value=text), dict(common, action="wrong")]


class Socket:
    def __init__(self):
        self.sent = []

    async def send(self, msg):
        self.sent.append(json.loads(msg))


class Stub:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    async def fast(self, q):
        self.calls.append((q.state.get("tiles"), list(q.wrong_answers)))
        return next(self.responses, None)

    def can_verify(self, q, c):
        return False


def snapshot(kind, **override):
    return dict(dict(kind=kind, team="B", active="B", phase="answer", prompt="synthetic",
                     number=1, turn=2, rev=5, remaining=3, events=[], used={"B":0}), **override)


class Protocol(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ws = Socket()

    async def act(self, h, state):
        h.latest = state.copy()
        await h._decide_and_send(self.ws, state)
        return self.ws.sent[-1] if self.ws.sent else None

    def test_event_pairs(self):
        for kind in ("picture", "poem", "math", "riddle", "arc", "code", "cast", "object"):
            events = wrong("Old", number=0) + wrong("Own", team="B")
            split = wrong("Broken")
            split[1]["turn"] = 2
            events += split + wrong("CaseX")
            self.assertEqual(_extract_opponent_wrong_answers(snapshot(kind, events=events),0)[0],["CaseX"])
            self.assertEqual(_extract_opponent_wrong_answers(snapshot(kind, events=events),len(events)-1)[0],["CaseX"])
        events = wrong("42") + wrong("A",turn=2)
        self.assertEqual(_extract_opponent_wrong_answers(snapshot("math", events=events),0)[0],["42"])
        self.assertEqual(_extract_opponent_wrong_answers(snapshot("math", hint="choices", events=events),0)[0],["A"])

    async def test_turnover(self):
        for kind in ("picture", "poem", "riddle", "code", "object", "arc"):
            solver = Stub(cand("New"))
            h = MatchSessionHandler(None,solvers={kind:solver})
            state = snapshot(kind, events=wrong("CaseX"))
            q = h._ensure_session(state)
            q.record_candidate(cand("casex",.99))
            sent = await self.act(h,state)
            self.assertEqual(sent["value"],"New")
            self.assertEqual(solver.calls,[(None,["CaseX"])])

    async def test_margin_and_choice(self):
        h = MatchSessionHandler(None,solvers={"math":Stub()})
        state = snapshot("math",events=wrong("2"),remaining=.28)
        q = h._ensure_session(state)
        q.record_candidate(cand("2.00"))
        q.record_candidate(cand("3",.8))
        self.assertEqual((await self.act(h,state))["value"],"3")
        qstate = snapshot("math",events=wrong("A"),hint="choices",remaining=.28,rev=6)
        self.assertEqual((await self.act(h,qstate))["value"],"B")
        self.assertFalse(h.solvers["math"].calls)

    async def test_cold_help(self):
        for kind in ("math", "picture", "poem"):
            solver = Stub(cand("3"))
            h = MatchSessionHandler(None,solvers={kind:solver},help_if_free=True)
            self.assertEqual((await self.act(h,snapshot(kind)))["action"],"answer")
            self.assertEqual(len(solver.calls),1)

    async def test_cast_two_votes_and_backup(self):
        base = snapshot("cast",prompt="候选名单：甲、乙、丙、丁、戊、己、庚、辛、壬",
                        tiles=[1,5],picked=["B"],image="old")
        good = cand("丁",valid_orders=2,missing_orders=1,agreement_3way=2)
        h = MatchSessionHandler(None,solvers={"cast":Stub(good)},help_if_free=True)
        self.assertEqual((await self.act(h,base))["value"],"丁")
        for denied in (False, True):
            solver = Stub(cand("丁",.25), None)
            h = MatchSessionHandler(None,solvers={"cast":solver},help_if_free=True)
            self.assertEqual((await self.act(h,base))["action"],"help")
            events = [dict(action="help",team="B")] + (wrong("丁") if denied else [])
            new = dict(base,tiles=[1,5,8],hint="extra",events=events,image="new",rev=6)
            answer = await self.act(h,new)
            self.assertEqual(answer["value"],"甲" if denied else "丁")
            self.assertEqual(len(solver.calls),2)
            self.assertFalse(h.session.candidates)

    async def test_cancel_and_retry(self):
        started = asyncio.Event()
        class Solver(Stub):
            async def fast(self, q):
                started.set()
                await asyncio.sleep(10)
        q = QuestionSession("1","riddle",None,solver=Solver(),deadline_s=2)
        await q.start_preview()
        await started.wait()
        waiter = asyncio.create_task(q.ensure_fast())
        await asyncio.sleep(0)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        self.assertFalse(q._tasks)
        q.solver = Stub(cand("ok"))
        self.assertEqual((await q.on_event("my_turn")).answer,"ok")

    async def test_equal_code_verify(self):
        class Code(Stub):
            count=0
            async def verify(self,q):
                self.count+=1
                return cand("pass",retryable=self.count==1)
            def can_verify(self,q,c):
                return True
        solver=Code(cand("pass"))
        q=QuestionSession("1","code",None,solver=solver,deadline_s=2)
        for _ in range(3):
            self.assertEqual((await q.on_event("my_turn")).answer,"pass")
        self.assertEqual(solver.count,2)

    async def test_trace(self):
        class SocketStream(Socket):
            async def __aiter__(self):
                yield json.dumps(snapshot("picture",online=["A","B"],events=wrong("Old")))
                for _ in range(100):
                    if self.sent:
                        break
                    await asyncio.sleep(.001)
                yield json.dumps(dict(rev=6,phase="finished",number=1))
        ws = SocketStream()
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, LMFS_TRACE_DIR=folder):
            h=MatchSessionHandler(None, solvers={"picture":Stub(cand("New"))})
            await h.play(ws)
            rows = [json.loads(line) for line in next(Path(folder).glob("*.jsonl")).read_text("utf8").splitlines()]
        self.assertTrue(rows[-1]["complete"])
        self.assertEqual(rows[-1]["event"],"sealed")
        self.assertEqual([r["event"] for r in rows if r["event"] in ("excluded","decision","sent")],
                         ["excluded","decision","sent"])
        self.assertEqual(ws.sent[0]["value"],"New")
