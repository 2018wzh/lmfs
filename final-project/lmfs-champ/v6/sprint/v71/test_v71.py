"""Synthetic CPU tests only. The fake calculator has no eval or execution."""
import asyncio,base64,unittest,io,time,os,json
from unittest.mock import patch
from collections import Counter
from types import SimpleNamespace as S
from PIL import Image,ImageDraw
from harness.session import QuestionSession
from harness.solvers import MathSolver,PictureSolver
from harness.visual_recheck import build,review_view
from harness.exact_check import exact_integer,public_colors,preserve_fast
from harness.flexible import cap_for_time,code_budget
from serving.backend import GenerationResult
def png(full=False):
    img=Image.new('RGB',(300,240),'white')
    pen=ImageDraw.Draw(img)
    for i in range(25):pen.line((30+i*4,10,30+i*4,90),'black',2)
    pen.rectangle((110,95,179,150),fill='red')
    if full:pen.rectangle((210,174,279,224),fill='blue')
    stream=io.BytesIO();img.save(stream,format='PNG')
    return stream.getvalue()
class Dummy:
    def __init__(self,answers):
        self.answers=answers; self.sent=[]; self.eval_count=0;self.cancelled=[]
    async def generate(self,r):
        text=self.answers[len(self.sent)]
        self.sent.append(r)
        if text=='wait':await asyncio.sleep(3)
        return GenerationResult(r.request_id,text,(1,2,3),'stop',2,9)
    async def generate_many(self,requests,**kw):
        return list(await asyncio.gather(*(self.generate(x)for x in requests)))
    def eval_math_calc(self,code,timeout_s):
        self.eval_count+=1
        value={'result=3+2':5,'result=6-1':5,'result=4+4':8,'result=9-1':8,'result=2*4':8}.get(code)
        return dict(status='done' if value is not None else 'bad',result=value)
    async def cancel(self,rid):self.cancelled.append(rid)

class Evidence(unittest.TestCase):
    def test_visual_crop(self):
        b=png()
        s=build('data:image/png;base64,'+base64.b64encode(b).decode(),'math')
        self.assertIsNotNone(s)
        data,m=s
        self.assertNotEqual(data,b)
        self.assertIn('roi',m)
        self.assertEqual(m['layout'],'below')
        with Image.open(io.BytesIO(data)) as im:
            self.assertLessEqual(im.width*im.height,540000)
    def test_visible_tiles_only(self):
        # Every pixel changed here is outside tiles 1 and 5.
        self.assertEqual(build(png(True),'cast',(1,5))[0],build(png(False),'cast',(1,5))[0])
        self.assertNotEqual(build(png(True),'cast',(1,9))[0],build(png(False),'cast',(1,9))[0])
        for tiles in [[1],[1,1],[1,10],[0,3]]:self.assertIsNone(build(png(),'cast',tiles))
    def test_no_output_for_solid(self):
        b=io.BytesIO();Image.new('RGB',(180,180),'white').save(b,format='PNG')
        self.assertIsNone(build(b.getvalue(),'math'))
        with self.assertRaises(ValueError):build('http://forbidden.invalid','math')
    def test_exact(self):
        eps=2.9999999999999996
        self.assertEqual(exact_integer('a=0.1+0.2\nresult=a*10',eps),3)
        self.assertEqual(exact_integer('import math\nresult=3*math.pi/math.pi',eps),3)
        for code in ['result=2.99999999999','result=math.pi','result=3.1','result=3/0','result=2**300','result=1e-12','result=7\nprint(3)']:
            self.assertIsNone(exact_integer(code,eps))
        self.assertIsNone(exact_integer('result=0.000000000001',1e-12))
    def test_cluster(self):
        r=dict(chosen='7.000000000000001',source='fast_plus_multi_calc_agree')
        self.assertEqual(preserve_fast(r,'7')['chosen'],'7')
        for value in ['7.001','0','8']:
            self.assertIs(preserve_fast(r,value),r)
        self.assertEqual(preserve_fast(dict(chosen='0.00000000000000001',source=r['source']),'0')['chosen'],'0.00000000000000001')
    def test_colors(self):
        pairs=[([],[[1,2]]),([],[[4,5]])]
        a,b,c='[[2,2]]','[[2,7]]','[[2,1]]'
        self.assertEqual(public_colors(pairs,Counter({a:3,b:1})),b)
        for t in [{a:1,b:1},{a:2,b:1,c:1},{a:3},{b:3,a:1}]:
            self.assertIsNone(public_colors(pairs,Counter(t)))
        self.assertIsNone(public_colors(pairs[:1],Counter({a:3,b:1})))
    def test_length(self):
        self.assertLessEqual(cap_for_time(.7,160,224),64)
        with patch.dict(os.environ,V71_FLEX='1'):
            specs=[dict(max_tokens=512),dict(max_tokens=512),dict(max_tokens=256)]
            long=code_budget(specs,S(valid=True,meta={'length_cut':True}),4)
            self.assertEqual([s['max_tokens']for s in long],[640,512,256])
            self.assertEqual([s['max_tokens']for s in code_budget(specs,None,.6)],[128]*3)
            self.assertEqual(specs[0]['max_tokens'],512)

class Runtime(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        ctx=patch.dict(os.environ,V71_FLEX='1',V71_EXACT='1',V71_IMAGES='1',V6_MATH_VIEWS='1',
                       V7_MATH_FACTS='0',V6_NUMERIC_VOTE='0',V7_PICTURE_ALT='1')
        ctx.start();self.addCleanup(ctx.stop)
    def setup_session(self,answers,deadline=10):
        f=Dummy(answers)
        solver=MathSolver(sandbox=f,math_multi_calc=True)
        s=QuestionSession('synthetic','math',f,solver=solver,state={'image':png(),'prompt':'Find the smallest grid path sum.'},deadline_s=deadline)
        return f,solver,s
    async def run_math(self,answers,deadline=10):
        f,solver,s=self.setup_session(answers,deadline)
        s.record_candidate(await solver.fast(s))
        p=await solver.verify(s)
        return f,s,p
    async def test_early_exit(self):
        f,s,p=await self.run_math(['5','result=3+2','result=6-1'])
        self.assertEqual((len(f.sent),f.eval_count),(3,2))
        self.assertEqual(f.sent[1].max_tokens,224)
        self.assertEqual(s.v71_log[-1]['mode'],'verified')
        self.assertEqual(p.answer,'5')
    async def test_conflict_zoom(self):
        f,s,p=await self.run_math(['5','result=4+4','result=9-1','result=2*4','result=3+2'])
        self.assertEqual(len(f.sent),5)
        self.assertNotEqual(f.sent[3].image,f.sent[0].image)
        self.assertEqual(f.sent[4].image,f.sent[0].image)
        self.assertIn('magnified',f.sent[3].prompt)
        self.assertTrue(any(e.get('event')=='visual_result' and e['status']=='ok' for e in s.v71_log))
        self.assertEqual(p.answer,'8')
    async def test_duplicate_requires_check(self):
        f,s,p=await self.run_math(['5','result=3+2','result=3+2','result=4+4','result=9-1'])
        self.assertEqual(len(f.sent),5)
        self.assertEqual(s.v71_log[-1]['reason'],'duplicate')
    async def test_fallback_and_disabled(self):
        f,s,p=await self.run_math(['5'],.6)
        self.assertEqual(len(f.sent),1)
        self.assertEqual(s.v71_log[0]['mode'],'fast')
        with patch.dict(os.environ,V71_FLEX='0',V71_IMAGES='0'):
            f,s,p=await self.run_math(['5','result=3+2','result=6-1','result=4+4','result=9-1'])
            self.assertEqual(len(f.sent),5)
            self.assertFalse(hasattr(s,'v71_log'))
    async def test_cancelled(self):
        f,solver,s=self.setup_session(['5','wait','wait'])
        s.record_candidate(await solver.fast(s))
        job=asyncio.create_task(solver.verify(s))
        for i in range(80):
            if len(f.sent)>=3:break
            await asyncio.sleep(.002)
        job.cancel()
        with self.assertRaises(asyncio.CancelledError):await job
        self.assertEqual(len(f.sent),3);self.assertEqual(s._active_requests,{})
    async def test_picture_view(self):
        f=Dummy(['短答','短答'])
        solver=PictureSolver()
        s=QuestionSession('demo','picture',f,solver=solver,state={'image':png(),'prompt':'请猜人名'},deadline_s=6)
        s.record_candidate(await solver.fast(s))
        result=await solver.verify(s)
        self.assertEqual(result.answer,'短答')
        self.assertNotEqual(f.sent[0].image,f.sent[1].image)
    async def test_stale(self):
        f,solver,s=self.setup_session([])
        s.opponent_active=True
        self.assertIsNone(await review_view(s,'math','conflict',time.monotonic()+1))
