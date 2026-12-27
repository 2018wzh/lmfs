from pathlib import Path
import asyncio,sys,os,time,unittest
from unittest.mock import patch
from types import SimpleNamespace as S
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'resolve80'))
from harness import tie_review as tr,trace_log
def fixture(vals=('5','8'),fast='11'):
    return dict(source='split',chosen=vals[0],confidence=.55,conflict=True,valid=True,
        clusters=[dict(value=v,has_fast=v==fast,distinct_asts=2 if len(vals)==2 else 1)for v in vals])
class Session:
    max_inflight=2
    state={'prompt':'Compute the number.', 'image':b'test'}
    generation_id=7
    opponent_active=False
    is_current=lambda self,x:self.generation_id==x
    aborted_request_ids=set()
    safe_remaining_ms=lambda self:3000
    is_excluded=lambda self,x:False
    def __init__(self):
        self.calls=[]
        self.lines=['result=6-1','result=4+1']
        self.mode='ok'
    async def call_score(self,q,ids,im):
        if self.mode=='wait':await asyncio.sleep(10)
        self.calls.append(q)
        if self.mode=='stale':self.opponent_active=True
        p=[.03]*4
        p[0 if self.mode=='disagree'or len(self.calls)==1 else 3]=.91
        return S(probs=p)
    async def call_generate_many(self,reqs,**kw):
        t=self.lines[len(self.calls)];self.calls.append(reqs[0])
        return [S(text=t,request_id=reqs[0].request_id,finish_reason='stop',token_ids=(1,))]
async def calc(code,seconds):
    return {'value':{'result=6-1':5,'result=4+1':5,'result=9-1':8,'result=10+1':11}.get(code)}
class Test(unittest.IsolatedAsyncioTestCase):
    def test_gate(self):
        for v in [('5','8'),('5','8','3'),('1','2','3','4')]:self.assertEqual(tr.eligible(fixture(v),'11'),list(v))
        for r in [fixture(fast='5'),dict(fixture(),confidence=.85),dict(fixture(),facts_verified=True),dict(fixture(),conflict=False)]:
            self.assertIsNone(tr.eligible(r,'11'))
        self.assertIsNone(tr.eligible(fixture(),'5'))
    async def call(self,s,mode,v=None,span=3):
        return await tr.review(s,v or fixture(),'11',time.monotonic()+span,calc,['result=2+3'],mode)
    async def test_score(self):
        s=Session();t=await self.call(s,'vote')
        self.assertEqual(t['source'],'review_vote')
        self.assertEqual(t['chosen'],'5')
        for mode in ('disagree','stale','wait'):
            s=Session();s.mode=mode;g=fixture()
            self.assertIs(g,await self.call(s,'vote',g))
    async def test_guard(self):
        for mode in ('vote','both','recalc'):
            s=Session();g=fixture()
            self.assertIs(g,await self.call(s,mode,g,.12));self.assertFalse(s.calls)
            s.opponent_active=True
            self.assertIs(g,await self.call(s,mode,g));self.assertFalse(s.calls)
    async def test_programs(self):
        t=await self.call(Session(),'recalc')
        self.assertEqual(t['source'],'review_recalc')
        for lines in [('result=6-1','result=9-1'),('result=4+1','result=10+1'),('result=2+3','result=2+3')]:
            s=Session();s.lines=lines;g=fixture()
            self.assertIs(await self.call(s,'recalc',g),g)
    async def test_cancel(self):
        s=Session();s.mode='wait'
        t=asyncio.create_task(self.call(s,'vote'));await asyncio.sleep(.01);t.cancel()
        with self.assertRaises(asyncio.CancelledError):await t
if __name__=='__main__':unittest.main()
