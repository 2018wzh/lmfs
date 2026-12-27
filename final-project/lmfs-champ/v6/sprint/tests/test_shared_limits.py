"""CPU-only. No model, task banks, network, or wall-clock server dependencies."""
import asyncio
import json
import os
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import httpx

from harness import trace_log
from harness.session import QuestionSession
from serving.backend import GenerationRequest as Req, VLLMBackend


class Tokenizer:
    @staticmethod
    def encode(text, **kw):
        return list(map(ord, text))


class Transport:
    def __init__(self, delay=.003):
        self.delay = delay
        self.active = self.peak = 0
        self.calls = []
        self.hold = asyncio.Event()
        self.hold.set()

    async def __call__(self, request):
        payload = json.loads(request.content)
        self.calls.append(payload)
        self.active += 1
        self.peak = max(self.active, self.peak)
        try:
            await self.hold.wait()
            await asyncio.sleep(self.delay)
            if payload.get("stream"):
                if payload["prompt"] == "fail":
                    return httpx.Response(503)
                choice = {"text":"ok", "token_ids":[1], "finish_reason":"stop"}
                return httpx.Response(200,text="data: " + json.dumps({"choices":[choice]}) + "\n\ndata: [DONE]\n")
            if "prompt_logprobs" in payload:
                ids = payload["prompt"]
                choice = dict(prompt_token_ids=ids, prompt_logprobs=[{str(i):{"logprob":-.2}} for i in ids])
            else:
                choice = dict(logprobs={"top_logprobs":[{"token_id:1":-.2,"token_id:2":-.9}]})
            return httpx.Response(200,json={"choices":[choice]})
        finally:
            self.active -= 1


def client(transport, peak=4, shared="1"):
    with patch.dict(os.environ, LMFS_SHARED=shared, LMFS_MAX_ACTIVE=str(peak)):
        return VLLMBackend("synthetic",tokenizer=Tokenizer(),transport=httpx.MockTransport(transport))


def code():
    return Req("[CODE]\nsolve",max_tokens=512)


async def until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(.001)


class Limits(unittest.IsolatedAsyncioTestCase):
    def empty(self,b):
        self.assertFalse(b._active)
        self.assertFalse(b._streams)
        self.assertFalse(b._gate.active)
        self.assertFalse(b._gate.waiting)
        self.assertFalse(b._gate.owners)

    async def test_default_unmodified(self):
        t=Transport()
        with patch.dict(os.environ,LMFS_MAX_ACTIVE="invalid"):
            os.environ.pop("LMFS_SHARED",None)
            async with VLLMBackend("synthetic", transport=httpx.MockTransport(t)) as b:
                self.assertIsNone(b._gate)
                out=await b.generate_many([Req("normal") for _ in range(6)])
                self.assertEqual([x.text for x in out],["ok"]*6)
                self.assertEqual(t.peak,6)
        with self.assertRaises(ValueError):
            client(t,5)

    async def test_limits(self):
        for peak in (2,3,4):
            t=Transport()
            async with client(t,peak) as b:
                await asyncio.gather(*[b.generate(Req("short")) for _ in range(8)])
                self.assertEqual(t.peak,2)
                await asyncio.gather(*[b.generate_many([code() for _ in range(7)]) for _ in range(3)])
                self.assertEqual(t.peak,peak)
                self.empty(b)

    async def test_mix_and_stress(self):
        t=Transport()
        async with client(t) as b:
            async def wave():
                values=await asyncio.gather(
                    b.generate(Req("ordinary")), b.score("答案：",[1,2]),
                    b.score_continuation(["a","c"],["b","d"]),
                    b.generate_many([code() for _ in range(6)]))
                self.assertEqual(values[1].top1,1)
                self.assertEqual(len(values[2].sequences),2)
                self.assertTrue(all(values[3]))
            await asyncio.gather(*[wave() for _ in range(20)])
            self.assertEqual(t.peak,4)
            self.assertEqual(b.request_count,200)
            self.empty(b)

    async def test_priority_and_deadline(self):
        t=Transport()
        t.hold.clear()
        async with client(t) as b:
            jobs=[asyncio.create_task(b.generate(Req("ordinary"))) for _ in range(4)]
            await until(lambda: len(b._gate.waiting)==2)
            q=QuestionSession("1","math",b,deadline_s=3,state=dict(phase="answer",team="A",active="A"))
            fast=asyncio.create_task(q.call_generate(Req("urgent")))
            await until(lambda: t.active==3)
            self.assertEqual(t.calls[-1]["prompt"],"urgent")
            expired=QuestionSession("2","math",b,deadline_s=.28)
            for coro in (expired.call_generate(Req("never")),expired.call_score("答案：",[1,2]),
                         expired.call_score_continuation(["a"],["b"])):
                with self.assertRaises(TimeoutError):
                    await coro
            self.assertEqual(len(t.calls),3)
            t.hold.set()
            await asyncio.gather(*jobs,fast)
            self.empty(b)

    async def test_overdue_wakeup_and_batch_timeout(self):
        t=Transport(0)
        t.hold.clear()
        async with client(t,2) as b:
            jobs=[asyncio.create_task(b.generate(Req("hold"))) for _ in range(2)]
            await until(lambda: t.active==2)
            # Advance only the backend monotonic clock. The event-loop
            # timeout has not fired when the delayed waiters are resumed.
            clock=SimpleNamespace(perf_counter=time.perf_counter,monotonic=time.monotonic)
            with patch("serving.backend.time",clock):
                deadline=time.monotonic()+10
                batch=asyncio.create_task(b.generate_many([code() for _ in range(8)],
                                        deadline=deadline,max_inflight=2))
                await until(lambda: len(b._gate.waiting)==2)
                clock.monotonic=lambda: deadline+.5
                t.hold.set()
                self.assertEqual(await batch,[None]*8)
                await asyncio.gather(*jobs)
            self.assertEqual(len(t.calls),2)
            self.empty(b)

    async def test_queued_id_cancel_and_whole_batch(self):
        t=Transport()
        t.hold.clear()
        async with client(t,2) as b:
            reqs=[code() for _ in range(12)]
            batch=asyncio.create_task(b.generate_many(reqs,max_inflight=1))
            await until(lambda: len(b._active)==12)
            await b.cancel(reqs[-1].request_id)
            self.assertNotIn(reqs[-1].request_id,b._active)
            self.assertEqual(len(t.calls),1)
            batch.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await batch
            self.empty(b)
            t.hold.set()
            self.assertEqual((await b.generate(Req("next"))).text,"ok")

    async def test_no_late_continuation(self):
        t=Transport()
        t.hold.clear()
        async with client(t) as b:
            q=QuestionSession("1","poem",b,deadline_s=10)
            clock=SimpleNamespace(perf_counter=time.perf_counter,monotonic=time.monotonic)
            with patch("serving.backend.time",clock):
                job=asyncio.create_task(q.call_score_continuation(["a","b"],["c","d"]))
                await until(lambda: t.active==1)
                clock.monotonic=lambda: q.deadline_at+1
                t.hold.set()
                with self.assertRaises(TimeoutError):
                    await job
            self.assertEqual(len(t.calls),1)
            self.empty(b)

    async def test_inflight_timeout_and_error(self):
        t=Transport()
        t.hold.clear()
        async with client(t,3) as b:
            out=await b.generate_many([code() for _ in range(10)],deadline=time.monotonic()+.08)
            self.assertEqual(out,[None]*10)
            self.assertEqual(t.peak,3)
            self.empty(b)
            t.hold.set()
            out=await b.generate_many([Req("fail"),Req("normal")])
            self.assertIsNone(out[0])
            self.assertEqual(out[1].text,"ok")
            self.empty(b)

    async def test_close(self):
        t=Transport()
        t.hold.clear()
        async with client(t,2) as b:
            jobs=[asyncio.create_task(b.score("答案：",[1,2])) for _ in range(5)]
            await until(lambda: len(b._gate.waiting)==3)
        self.assertTrue(all(j.cancelled() for j in jobs))
        self.empty(b)
        with self.assertRaises(RuntimeError):
            await b.generate(Req("late"))

    async def test_trace_context(self):
        entries=[]
        class Sink:
            def put(self,event,frame,data):
                entries.append((event,frame,data))
        token=trace_log._log.set(Sink())
        try:
            async with client(Transport()) as b:
                async def submit(number):
                    trace_log.bind(dict(number=number,rev=number),str(number))
                    await b.generate_many([Req("a"),Req("b")])
                await asyncio.gather(*[submit(i) for i in range(8)])
        finally:
            trace_log._log.reset(token)
        starts={d["request"]:f for e,f,d in entries if e=="model_begin"}
        ends={d["request"]:f for e,f,d in entries if e=="model_end"}
        self.assertEqual(len(starts),16)
        self.assertEqual(starts,ends)
        self.assertEqual(set(f["number"] for f in ends.values()),set(range(8)))
