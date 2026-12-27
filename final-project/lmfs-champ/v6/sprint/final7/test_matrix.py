"""Regression and identical-input synthetic checks. No assessment inputs."""
import asyncio,json,os,sys,time,unittest,dataclasses
from pathlib import Path
from unittest.mock import patch
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D/(os.getenv('Z7_IMPORT','matrix72'))),str(D.parent/'v71')]
import test_v71 as base
from harness import trace_log
from harness.flexible import cap_for_time
class Matrix(base.Runtime):
    async def test_grid(self):
        branches={}
        for fixed in (0,1):
            for original in (0,1):
                with patch.dict(os.environ,V72_FIXED=str(fixed),V72_ORIGINAL=str(original)):
                    sink,key=trace_log.begin_local()
                    f,s,p=await self.run_math(['5','result=4+4','result=9-1','result=2*4','result=3+2'])
                    observed=trace_log.finish_local(sink,key)
                    json.dumps(observed,allow_nan=False)
                    self.assertEqual(observed['dropped'],0)
                    self.assertEqual(len(f.sent),5)
                    self.assertEqual(p.answer,'8')
                    self.assertEqual(f.sent[0].image==f.sent[3].image,bool(original))
                    self.assertEqual([x.max_tokens for x in f.sent[-2:]],[160 if fixed else 224,160])
                    by=lambda kind:[v['fields'] for v in observed['events'] if v['event']==kind]
                    self.assertEqual(len(by('trigger')),1)
                    self.assertEqual([l['request']for l in by('calc_link')],[x.request_id for x in f.sent[1:]])
                    self.assertEqual([l['slot']for l in by('calc_link')],[0,1,2,3])
                    self.assertEqual(len(by('math_branch')),4)
                    self.assertEqual(len(by('calc_sandbox')),6)
                    self.assertEqual(len(by('math_selection')),1)
                    branches[fixed,original]=f.sent
        for k,reqs in branches.items():
            for i,r in enumerate(reqs):
                ref=branches[0,0][i]
                self.assertEqual((r.prompt,r.temperature,r.seed),(ref.prompt,ref.temperature,ref.seed))
                if i!=3:self.assertEqual((r.max_tokens,r.image),(ref.max_tokens,ref.image))
    async def test_record_skips(self):
        sink,key=trace_log.begin_local()
        f,s,p=await self.run_math(['5','result=3+2','result=6-1'])
        logs=trace_log.finish_local(sink,key)
        plan=next(v['fields']for v in logs['events']if v['event']=='branch_plan')
        self.assertEqual(plan['skipped'],[2,3])
    async def test_cancellation_trace(self):
        sink,key=trace_log.begin_local()
        await self.test_cancelled()
        logs=trace_log.finish_local(sink,key)
        self.assertTrue(any(x['event']=='math_tail' and x['fields']['reason']=='cancelled' for x in logs['events']))
    async def test_context_isolation(self):
        async def example(k):
            sink,key=trace_log.begin_local()
            await asyncio.sleep(0)
            trace_log.emit('local_tag',arm=k)
            await asyncio.sleep(0)
            return trace_log.finish_local(sink,key)
        for i,t in enumerate(await asyncio.gather(*(example(i)for i in range(4)))):
            self.assertEqual([x['fields']['arm']for x in t['events']],[i])
Evidence=base.Evidence
if __name__=='__main__':unittest.main()
