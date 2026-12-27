"""Purely synthetic V6 runtime regressions."""
import asyncio
import os
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import probe
from harness.session import Candidate, QuestionSession
from harness.solvers import PoemSolver
from harness.math_fusion import canonical_ast_signature
from harness.cast_ensemble import score_cast_ensemble
from contracts import prompt_protocol as pp


class Engine(unittest.IsolatedAsyncioTestCase):
    async def test_probes(self):
        for kind in ("picture", "poem"):
            for preview in (False, True):
                r = await probe.hint_probe(kind,preview)
                self.assertTrue(r["respects_hint"] and r["hint_in_request"])
        for wrong,used,action in [(False,0,"answer"),(True,0,"help"),(True,2,"answer")]:
            r = await probe.verify_probe(wrong, used)
            self.assertEqual(r["calc_batches"],[4])
            self.assertEqual(r["actions"][-1]["action"],action)
            if action == "answer":
                self.assertEqual(r["actions"][-1]["value"],"4")

    def test_signature(self):
        sig = canonical_ast_signature
        self.assertEqual(sig("a=2; result=a+1"),sig("b=2; result=b+1"))
        self.assertNotEqual(sig("a=2; result=a+1"),sig("a=2; result=1+a"))
        self.assertNotEqual(sig("result=1"),sig("result=2"))

    async def test_active_help_and_stale(self):
        ws = probe.Socket()
        for kind in ("picture","poem"):
            started = asyncio.Event()
            class Backend(probe.Backend):
                async def generate(self, req):
                    if not started.is_set():
                        started.set()
                        try:
                            await asyncio.sleep(20)
                        except asyncio.CancelledError:
                            return NS(text="旧答")
                    return await super().generate(req)
            handler = probe.pk_server.MatchSessionHandler(Backend(kind))
            state = dict(team="A",active="A",kind=kind,prompt="春山如画，____。",
                         remaining=5,phase="preview",rev=1,number=1,events=[])
            handler.latest = state
            await handler._decide_and_send(ws,state)
            await asyncio.wait_for(started.wait(),1)
            old = handler.session
            hint = "首字为青" if kind == "picture" else "春山如画，清泉白_。"
            handler.latest = dict(state,rev=2,phase="answer",hint=hint,
                                  events=[dict(action="help",team="A",value=hint)])
            await handler._decide_and_send(ws,handler.latest)
            self.assertTrue(old.is_purged)
            self.assertIn("青" if kind=="picture" else "白石",ws.data[-1]["value"])
            self.assertFalse(old.record_candidate(Candidate("late",1,True,"fake",0)))
            await handler._close_current_session()

    async def test_versions(self):
        b = probe.Backend("picture")
        handler = probe.pk_server.MatchSessionHandler(b)
        ws = probe.Socket()
        state = dict(team="B",active="B",kind="picture",prompt="X",remaining=5,
                     phase="answer",number=1,events=[])
        for rev,delta in enumerate([{}, {}, dict(image="y"),dict(template="q"),
                                    dict(model="z"),dict(tiles=[1]),dict(candidates=["x"]),
                                    dict(excluded=["X"]),dict(number=2)],1):
            state.update(delta,rev=rev)
            handler.latest = state.copy()
            await handler._decide_and_send(ws,state)
            self.assertEqual(len(b.prompts),max(1,rev-1))
        await handler._close_current_session()

    async def test_margin_no_more_generation(self):
        b = probe.Backend("picture")
        handler = probe.pk_server.MatchSessionHandler(b)
        ws = probe.Socket()
        state = dict(team="A",active="A",kind="picture",prompt="X",remaining=5,
                     phase="preview",number=1,events=[],rev=1)
        handler.latest = state
        await handler._decide_and_send(ws,state)
        await handler.session._await_fast_if_needed()
        handler.latest = dict(state,phase="answer",rev=2,remaining=.28)
        for _ in range(2):
            await handler._decide_and_send(ws,handler.latest)
        self.assertEqual(len(b.prompts),1)
        self.assertEqual(len(ws.data),1)
        self.assertEqual(ws.data[0]["value"],"红花")

    @patch.dict(os.environ,V6_POEM_WIDTH="3",V6_POEM_EARLY="1")
    async def test_early_cancel(self):
        stopped = []
        class Backend:
            count = 0
            async def generate(self, req):
                self.count += 1
                if self.count == 1:
                    await asyncio.sleep(.01)
                    return NS(text="春风")
                try:
                    await asyncio.sleep(5)
                finally:
                    stopped.append(1)
        q = QuestionSession("1","poem",Backend(),solver=PoemSolver(),deadline_s=4,
                            state={"prompt":"__，清泉。"})
        c = await asyncio.wait_for(q.solver.verify(q),1)
        self.assertEqual(c.answer,"春风，清泉。")
        self.assertEqual(len(stopped),2)
        self.assertFalse(q.active_request_ids())

    async def test_cancel_retry_and_budget(self):
        calls = []
        started = asyncio.Event()
        class Solver:
            async def verify(self, session):
                calls.append(1)
                if len(calls)==1:
                    started.set()
                    await asyncio.sleep(4)
                if len(calls)==2:
                    raise RuntimeError("transient")
                return Candidate("5",.9,True,"calc",0)
        q = QuestionSession("1","math",None,solver=Solver(),deadline_s=4)
        q.record_candidate(Candidate("4",.7,True,"math_fast",0))
        q.schedule_task("verify",q._run_verify(q.generation_id))
        await started.wait()
        await q.cancel_all()
        self.assertFalse(q.verified())
        await q._run_verify(q.generation_id)
        self.assertFalse(q.verified())
        await q._run_verify(q.generation_id)
        self.assertTrue(q.verified())
        self.assertEqual(q.numeric_first.answer,"4")
        await q._run_verify(q.generation_id)
        self.assertEqual(len(calls),3)
        q.exclude_answers(["5"])
        self.assertFalse(q.verified())
        q.set_deadline(.299)
        await q._run_verify(q.generation_id)
        self.assertEqual(len(calls),3)

    @patch.dict(os.environ,V6_POEM_WIDTH="2",V6_POEM_REVERSE="1",V6_POEM_EARLY="0")
    async def test_poem(self):
        class Backend:
            tokenizer = True
            live = peak = 0
            generated = 0
            async def generate(self, req):
                self.generated += 1
                i = self.generated
                self.live += 1
                self.peak=max(self.peak,self.live)
                try:
                    await asyncio.sleep(.01)
                    return NS(text="山水" if i==1 else "春风")
                finally:
                    self.live -= 1
            async def score_continuation(self, prompts, continuations, image):
                pairs.extend(zip(prompts,continuations))
                return NS(sequences=[NS(total_logprob=-1 if "春风" in p else -3) for p in prompts])
        pairs=[]
        b=Backend()
        q=QuestionSession("1","poem",b,solver=PoemSolver(),deadline_s=3,
                          state={"prompt":"__，清泉。"})
        c=await q.solver.verify(q)
        self.assertEqual(c.answer,"春风，清泉。")
        self.assertEqual(b.peak,2)
        self.assertEqual(len(pairs),4)
        self.assertTrue(all("清泉" not in p for p,t in pairs if t=="清泉"))

    @patch.dict(os.environ,V6_BALANCED_CAST="1")
    async def test_cast(self):
        names=list("甲乙丙丁戊己庚辛壬")
        orders=[]
        async def score(prompt,token_ids,image):
            order=pp.parse_cast_candidates(prompt)
            orders.append(order)
            return NS(probs=[int(name=="丁") for name in order])
        result=await score_cast_ensemble(score,"x",None,names=names)
        self.assertEqual(result.best_name,"丁")
        for name in names:
            pos=[o.index(name) for o in orders]
            self.assertEqual(len({i%3 for i in pos}),3)
            self.assertEqual(len({i//3 for i in pos}),3)
            self.assertEqual(sum(pos),12)
        for i,a in enumerate(names):
            for b in names[i+1:]:
                self.assertEqual({o.index(a)<o.index(b) for o in orders},{True,False})


if __name__ == "__main__":
    unittest.main()
