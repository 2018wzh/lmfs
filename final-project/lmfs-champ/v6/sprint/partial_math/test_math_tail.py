"""Synthetic-only tests of the overlay, actual shared gate and Trace class bodies."""
from __future__ import annotations

import ast
import asyncio
from dataclasses import asdict
import dataclasses
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

HERE = Path(__file__).resolve().parent
SPRINT = HERE.parent
sys.path[:0] = [str(HERE), str(SPRINT/"runtime")]
import math_tail
from harness import solvers
from harness.session import Candidate, QuestionSession
from serving.backend import GenerationRequest, GenerationResult, VLLMBackend


def trace_class():
    # Import only the two wrapper class definitions, no evaluator initialization.
    ns = dict(asdict=asdict, dataclasses=dataclasses, SEED=44,
              ev=SimpleNamespace(clean=lambda s: s, output_flags=lambda *a: {}))
    for file in [SPRINT.parent/"evaluate_v6.py", SPRINT/"sprint_eval.py"]:
        node = next(n for n in ast.parse(file.read_text("utf8")).body
                    if isinstance(n, ast.ClassDef) and n.name == "Trace")
        exec(compile(ast.Module([node], []), str(file), "exec"), ns)
        ns["impl"] = SimpleNamespace(Trace=ns["Trace"])
    return ns["Trace"]


def overlay_solver():
    # Apply the sidecar patch to a string, never to the accepted runtime file.
    text = Path(solvers.__file__).read_text("utf8")
    if "V7_MATH_TAIL" not in text:
        for hunk in re.split(r"^@@.*\n", (HERE/"solvers.patch").read_text("utf8"), flags=re.M)[1:]:
            lines = hunk.splitlines()
            before = "\n".join(x[1:] for x in lines if not x.startswith("+"))
            after = "\n".join(x[1:] for x in lines if not x.startswith("-"))
            if text.count(before) != 1:
                raise AssertionError("Patch does not match MathSolver")
            text = text.replace(before, after)
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "MathSolver")
    ns = vars(solvers).copy()
    exec(compile(ast.Module([node], []), "overlaid_solver", "exec"), ns)
    return ns["MathSolver"]


Trace = trace_class()
Solver = overlay_solver()


def requests():
    return [GenerationRequest(f"calc{i}", max_tokens=160, temperature=i/5) for i in range(4)]


class FakeBatch:
    """Noncooperative batch deadline, cooperative parent cancellation."""
    def __init__(self, blocked=()):
        self.blocked = set(blocked)
        self.batches, self.finished, self.cancelled = [], [], []
        self.active = self.peak = 0
        self.wait = asyncio.Event()

    async def generate_many(self, reqs, **kw):
        self.batches.append(reqs)
        self.active += 1
        self.peak = max(self.peak, self.active)
        indexes = [round(r.temperature*5) for r in reqs]
        try:
            if self.blocked.intersection(indexes):
                await self.wait.wait()
            await asyncio.sleep(.003)
            return [GenerationResult(r.request_id, f"result={i+1}", (1,2),
                                     "length" if i == 2 else "stop", 0., 3.)
                    for r,i in zip(reqs,indexes)]
        except asyncio.CancelledError:
            self.cancelled.extend(indexes)
            await asyncio.sleep(.005)
            raise
        finally:
            self.finished.extend(indexes)
            self.active -= 1


class MockChecks:
    def eval_math_calc(self, code, timeout_s):
        # No dynamic code execution, file access or model calls.
        assert 0 < timeout_s <= 1
        return {"status": "done", "result": {f"result={i}":i for i in range(1,5)}[code]}


class Transport:
    def __init__(self, blocked):
        self.blocked = blocked
        self.calls = []
        self.active = self.peak = 0
        self.wait = asyncio.Event()

    async def __call__(self, request):
        data = json.loads(request.content)
        self.calls.append(data)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if data["prompt"] in self.blocked:
                await self.wait.wait()
            await asyncio.sleep(.003)
            choice = dict(text=data["prompt"], token_ids=[1], finish_reason="stop")
            return httpx.Response(200, text="data: " + json.dumps({"choices":[choice]}) + "\n\ndata: [DONE]\n")
        finally:
            self.active -= 1


async def until(predicate):
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(.002)


class PartialMath(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, V7_MATH_TAIL="1", V7_MATH_MAIN224="0",
                         V7_MATH_FACTS="0", V6_NUMERIC_VOTE="0", V6_MATH_SINGLE="guard")
        env.start()
        module = patch.dict(sys.modules, {"harness.math_tail": math_tail})
        module.start()
        self.addCleanup(env.stop)
        self.addCleanup(module.stop)

    def session(self, backend, **kwargs):
        q = QuestionSession("synthetic", "math", backend, solver=Solver(MockChecks(), math_multi_calc=True),
                            state={"prompt":"synthetic"}, **kwargs)
        q.record_candidate(Candidate("13", .70, True, "math_fast", time.monotonic(), {"mode":"numeric"}))
        return q

    def empty(self, q, backend, transport):
        self.assertEqual(q.active_request_ids(), ())
        self.assertFalse(backend._active or backend._streams or transport.active)
        gate = backend._gate
        if gate is not None:
            self.assertFalse(gate.active or gate.waiting or gate.owners)

    async def test_disabled_is_original_single_batch(self):
        backend = FakeBatch()
        q = self.session(backend)
        with patch.dict(os.environ, V7_MATH_TAIL="0", V7_MATH_MAIN224="1"):
            out = await q.solver.verify(q)
        self.assertNotIn("math_tail", out.meta)
        self.assertEqual([[r.max_tokens for r in b] for b in backend.batches], [[160]*4])

    async def test_slow_branch_does_not_discard_siblings(self):
        backend = FakeBatch([1])
        q = self.session(backend, deadline_s=.75)
        out = await q.solver.verify(q)
        diag = out.meta["math_tail"]
        self.assertEqual([e["source"] for e in q.math_numeric_evidence], ["FAST","CALC0","CALC2","CALC3"])
        self.assertEqual([s["status"] for s in diag["slots"]], ["completed","cancelled","completed","completed"])
        self.assertEqual(diag["slots"][2]["finish"], "length")
        self.assertEqual(diag["retained"], 3)
        self.assertLessEqual(diag["budget_ms"], 450)
        self.assertGreater(diag["remaining_ms"], 0)
        self.assertEqual(sorted(backend.finished), list(range(4)))
        self.assertEqual(backend.cancelled, [1])
        self.assertEqual(q.active_request_ids(), ())
        self.assertFalse(backend.active)

    async def test_slot_caps_ids_and_opt_in_length(self):
        backend = FakeBatch()
        q = self.session(backend, max_inflight=2)
        reqs, diag = requests(), {}
        with patch.dict(os.environ, V7_MATH_MAIN224="1"):
            output = await math_tail.collect(q, reqs, time.monotonic()+8, diag)
        self.assertEqual(diag["budget_ms"], 4000)
        self.assertEqual(diag["reserve_ms"], 350)
        self.assertEqual([r.request_id for r in output], [r.request_id for r in reqs])
        self.assertEqual([s["max_tokens"] for s in diag["slots"]], [224,160,160,160])
        self.assertEqual([r.max_tokens for r in reqs], [160]*4)
        self.assertEqual(backend.peak, 2)
        self.assertEqual(len({r.request_id for b in backend.batches for r in b}), 4)
        with self.assertRaises(ValueError):
            await math_tail.collect(q, [reqs[0], reqs[0]], time.monotonic()+2, {})
        self.assertEqual(len(backend.batches), 4)

    async def test_short_budget_and_stale_generation(self):
        backend = FakeBatch([1,2,3])
        q = self.session(backend)
        self.assertEqual(await math_tail.collect(q, requests(), time.monotonic()+.03, {}), [None]*4)
        self.assertEqual(backend.batches, [])
        d = {}
        task = asyncio.create_task(math_tail.collect(q, requests(), time.monotonic()+3, d))
        await until(lambda: 0 in backend.finished)
        q.purge()
        self.assertEqual(await asyncio.wait_for(task, .5), [None]*4)
        self.assertEqual(d["reason"], "stale")
        self.assertEqual(sorted(backend.finished), [0,1,2,3])
        self.assertFalse(backend.active)

    async def test_actual_trace_and_gate_two_four(self):
        for peak in (0,2,4):
            transport = Transport({"calc1"})
            with patch.dict(os.environ, LMFS_SHARED=str(int(peak>0)), LMFS_MAX_ACTIVE=str(peak)):
                client = VLLMBackend("synthetic",transport=httpx.MockTransport(transport))
            async with client as backend:
                sub = SimpleNamespace(kind="math", requests=[])
                trace = Trace(backend,sub)
                q = self.session(trace)
                reqs, d = requests(), {}
                out = await math_tail.collect(q, reqs, time.monotonic()+.35, d)
                self.assertEqual([r.text if r else None for r in out], ["calc0",None,"calc2","calc3"])
                self.assertEqual(len(transport.calls), 4)
                self.assertEqual(len({c["request_id"] for c in transport.calls}), 4)
                self.assertEqual([c.get("seed") for c in sorted(transport.calls,key=lambda c:c["prompt"])],
                                 [None] + [44*4099+i for i in (2,3,4)])
                self.assertEqual(trace.n, 4)
                self.assertEqual(len(sub.requests), 3)
                self.assertTrue(all(r["stage"] == "calc" for r in sub.requests))
                self.assertEqual({r["request_id"] for r in sub.requests},
                                 {s["request_id"] for s in d["slots"] if s["status"]=="completed"})
                self.assertLessEqual(transport.peak, 2 if peak else 4)
                self.empty(q,backend,transport)

    async def test_question_cancel_awaits_active_and_queued_tasks(self):
        for peak in (2,4):
            transport = Transport({f"calc{i}" for i in range(4)})
            with patch.dict(os.environ, LMFS_SHARED="1", LMFS_MAX_ACTIVE=str(peak)):
                client = VLLMBackend("synthetic",transport=httpx.MockTransport(transport))
            async with client as backend:
                q = self.session(Trace(backend,SimpleNamespace(kind="math",requests=[])))
                d = {}
                task = q.schedule_task("verify", math_tail.collect(q,requests(),time.monotonic()+4,d))
                await until(lambda: len(backend._gate.waiting)==2)
                await asyncio.wait_for(q.cancel_all(), 1.)
                self.assertTrue(task.cancelled())
                self.assertEqual(d["reason"], "cancelled")
                self.assertEqual(len(q.aborted_request_ids), 4)
                self.assertEqual(len(set(q.aborted_request_ids)), 4)
                self.empty(q,backend,transport)

    async def test_cancel_direct_verification_before_local_waiters_start(self):
        # An evaluator can call solver.verify directly without schedule_task.
        backend = FakeBatch([0,1,2,3])
        q = self.session(backend, max_inflight=2)
        d = {}
        task = asyncio.create_task(math_tail.collect(q,requests(),time.monotonic()+4,d))
        await until(lambda: backend.active == 2)
        await q.cancel_all()
        self.assertEqual(await asyncio.wait_for(task,.5), [None]*4)
        self.assertEqual(d["reason"], "cancelled")
        self.assertEqual(len(backend.batches), 2)
        self.assertEqual(sorted(backend.cancelled), [0,1])
        self.assertEqual([s["status"] for s in d["slots"]], ["cancelled","cancelled","stale","stale"])
        self.assertFalse(backend.active)
        self.assertEqual(q.active_request_ids(), ())


if __name__ == "__main__":
    unittest.main()
