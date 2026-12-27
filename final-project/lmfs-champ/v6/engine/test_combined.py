"""Negative controls for the integration candidate. Only synthetic prompts and generated grids."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from types import SimpleNamespace
import asyncio,io,itertools,random,unittest
from PIL import Image
from harness import cast_ensemble as ce,math_fusion as mf,arc_more as arc
from contracts import prompt_protocol as pp

class Integration(IsolatedAsyncioTestCase):
    def test_sandbox_total_is_not_an_individual_case(self):
        from harness.code_codet import _normalize_matrix_result
        from harness.sandbox import SandboxPool
        with SandboxPool(1) as pool:
            rows = pool.verify_code_matrix(['def f(x):\n    return x+1', 'def f(x):\n    return 2'],
                                           ['assert f(1)==2','assert f(2)==2'])
        self.assertEqual([r['passed'] for r in rows],[1,2])
        direct=_normalize_matrix_result(rows,2,2)
        wrapped=_normalize_matrix_result({'results':[dict(results=r['cases']) for r in rows]},2,2)
        self.assertEqual(direct,wrapped)
        self.assertEqual([[v['passed'] for v in r['results']] for r in direct],[[True,False],[True,True]])
        for row in [{'passed':1},{'cases':[{'passed':True}]},{'results':[{},{}]},None]:
            self.assertEqual(_normalize_matrix_result([row],1,2),[{'results':[],'crash':True}])
        self.assertTrue(_normalize_matrix_result([{'passed':True}],1,1)[0]['results'][0]['passed'])

    @patch.dict('os.environ',V6_REUSE_C0='1')
    async def test_greedy_reuse_is_scoped_to_the_same_request(self):
        from harness.solvers import CodeSolver,_reuse_code_first
        from dataclasses import replace
        prompt="Return the next integer.\ndef step(x):"
        answer="def step(x):\n    return x+1"
        spec=dict(tag="C0",temperature=0.,prompt=pp.build_code_prompt(prompt),max_tokens=512)
        result=SimpleNamespace(text=answer,finish_reason='stop')
        async def one(q):
            self.assertEqual(q.prompt,spec['prompt'])
            return result
        async def many(qs,timeout_s):
            self.assertEqual([q.prompt for q in qs],["independent","tests"])
            return [SimpleNamespace(text='alternative'),None]
        s=SimpleNamespace(state={'prompt':prompt},safe_remaining_ms=lambda:5300,
                          call_generate=one,call_generate_many=many)
        solve=CodeSolver(sandbox=object(),code_codet=True)
        best=await solve.fast(s)
        s.best_candidate=lambda:best
        self.assertTrue(best.valid)
        self.assertEqual(_reuse_code_first(best,[spec]),answer)
        for alt in [dict(prompt='different'),dict(temperature=.1),dict(tag='T0'),dict(max_tokens=150)]:
            self.assertIsNone(_reuse_code_first(best,[dict(spec,**alt)]))
        self.assertIsNone(_reuse_code_first(replace(best,valid=False),[spec]))
        async def run(raw,tests,generate,verify,**kwargs):
            specs=[spec,dict(spec,prompt='independent',tag='C1'),dict(spec,prompt='tests',tag='T0')]
            self.assertEqual(await generate(specs),[answer,'alternative',None])
            return SimpleNamespace(code=None)
        with patch('harness.solvers.run_codet',run):
            self.assertIsNone(await solve.verify(s))
        result.finish_reason='length'
        self.assertIsNone(_reuse_code_first(await solve.fast(s),[spec]))
        result.finish_reason='stop'
        with patch.dict('os.environ',V6_REUSE_C0='0'):
            self.assertNotIn('greedy_code',(await solve.fast(s)).meta)

    async def test_local_choice_is_numeric_and_never_reuses_a_help(self):
        from harness.numeric_vote import vote, candidates
        s=SimpleNamespace(state={"prompt":"What is two plus two?"},generation_id="test",
                          is_current=lambda i:True,safe_remaining_ms=lambda:3500)
        calls=[]
        async def score(q,ids,img):
            calls.append(q)
            return SimpleNamespace(probs=[.02,.93,.02,.03] if len(calls)==1 else [.03,.02,.02,.93])
        s.call_score=score
        data=dict(chosen="3",conflict=True,numeric_evidence=[
            dict(value="3"),dict(value="4"),dict(value="4.0"),dict(value="5",guard_flag="reject")])
        self.assertEqual(candidates(data),["3","4"])
        r=await vote(s,data)
        self.assertEqual(r["chosen"],"4")
        self.assertTrue(r["conflict"])
        self.assertEqual(len(calls),2)
        s.state["hint"]="A.3 B.4 C.5 D.6"
        self.assertIs(await vote(s,data),data)
        self.assertEqual(len(calls),2)
        s.state["hint"]=""
        s.safe_remaining_ms=lambda:100
        self.assertIs(await vote(s,data),data)

    @patch.dict('os.environ',V6_MATH_SINGLE='guard')
    async def test_single_is_not_consensus(self):
        async def generate(reqs):
            return [f"{x}=2\nresult={x}+2" for x in "abcd"]
        async def calc(code,timeout_s):
            return {"value":4}
        r=await mf.run_math_multi_calc("2+2",None,"5",True,generate,calc)
        self.assertEqual(r["chosen"],"4")
        self.assertTrue(r["conflict"])
        self.assertLess(r["confidence"],0.8)
        self.assertEqual(r["clusters"][0]["distinct_asts"],1)

    @patch.dict('os.environ',V6_MATH_VIEWS='1')
    async def test_diverse(self):
        unique=[]
        async def fn(codes):
            unique.extend(c['prompt'] for c in codes)
            return ['result=2+2','result=1+3','result=2*2','result=8//2']
        async def calc(expr,timeout_s):
            return dict(value=4)
        r=await mf.run_math_multi_calc('2+2',None,'4',True,fn,calc)
        self.assertEqual(len(set(unique)),4)
        self.assertEqual(unique[0],pp.build_math_calc_prompt('2+2'))
        self.assertEqual(r['chosen'],'4')
        self.assertTrue(all('2+2' in s for s in unique))

    @patch.dict('os.environ',V6_CAST_DEBIAS='1',V6_BALANCED_CAST='1')
    async def test_prior(self):
        names=list("甲乙丙丁戊己庚辛壬")
        b=io.BytesIO()
        Image.new("RGB",(24,24),(100,25,0)).save(b,format='PNG')
        events=[]
        async def fn(prompt,ids,img):
            order=pp.parse_cast_candidates(prompt)
            wrong=(Image.open(io.BytesIO(img)).getpixel((0,0))==(20,34,54))
            events.append(wrong)
            return SimpleNamespace(logprobs=[5 if a=='丁' else 0 if wrong else 4 if a=='甲' else -3 for a in order])
        res=await ce.score_cast_ensemble(fn,'',b.getvalue(),names=names,temperature=1.)
        self.assertEqual(sum(events),3)
        self.assertEqual(len(events),6)
        self.assertEqual(res.best_name,'甲')

    def test_metamorphic(self):
        rng=random.Random(611)
        for n in range(50):
            h,w=rng.randrange(2,13),rng.randrange(2,13)
            def instance():
                return [[rng.randrange(5) if rng.random()<.5 else 0 for _ in range(w)] for _ in range(h)]
            train=[instance() for _ in range(3)]
            x=instance()
            def project(mat):
                return [r[-1:]+r[:-1] for r in mat]
            r=arc.solve_arc_cpu([(z,project(z)) for z in train],x,250)
            if r is not None:
                self.assertEqual(r['output'],project(x))
        self.assertIsNone(arc.solve_arc_cpu([([[1]],[[1]]),([[1]],[[2]])],[[1]],200))

    def test_ambiguous(self):
        self.assertIsNone(arc.second([([[1,0],[0,0]],[[1,0],[0,0]])],[[0]],100))
        rng=random.Random(648)
        for n in range(18):
            def grid():
                return [[rng.randrange(10) for j in range(9)] for i in range(9)]
            self.assertIsNone(arc.solve_arc_cpu([(grid(),grid()) for _ in range(3)],grid(),120))
if __name__=='__main__':unittest.main()
