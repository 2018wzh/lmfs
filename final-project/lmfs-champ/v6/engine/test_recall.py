import asyncio
import json
import unittest
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
from contracts import prompt_protocol as pp
from harness.verse_recall import score_inputs,widths,backward,flip
from harness.solvers import create_session_for_question
from harness.arc_v6 import solve_arc_cpu
from harness.arc_search import ArcProgramSearch

class Recall(unittest.IsolatedAsyncioTestCase):
    @patch.dict('os.environ',V6_VERSE_MODE='title')
    async def test_title_branch_has_no_roster_and_respects_visible_suffix(self):
        from harness.verse_title import full_prompt, normalize_name
        self.assertIsNone(normalize_name('未确定'))
        self.assertIsNone(normalize_name("abc·def·ghi"))
        fake='假部·假节·假篇'
        calls=[]
        class T:
            tokenizer=None
            async def generate(self,req):
                return NS(text='错')
            async def generate_many(self,reqs,**kw):
                def one(q):
                    calls.append(q)
                    if '回答完整篇名' in q:return fake
                    if q==full_prompt(fake):return '松高月明清泉石上山水如画'
                    return '松高月明画中有人'
                return [NS(text=one(r.prompt),finish_reason='stop') for r in reqs]
        state=dict(prompt='＿＿＿＿。清泉石上，山水如画。',kind='poem',remaining=10)
        sess=create_session_for_question(state,T())
        sess.record_candidate(await sess.solver.fast(sess))
        out=await sess.solver.verify(sess)
        self.assertEqual(out.answer,'松高月明。清泉石上，山水如画。')
        self.assertEqual(calls.count(full_prompt(fake)),1)
        self.assertEqual(out.meta['origins']['松高月明'],['title0'])

    def test_anchor_aligns_only_visible_matches(self):
        from harness.poem_anchor import align, hints
        prompt = "＿＿＿＿，前路有人。"
        self.assertEqual(hints(prompt), ["前路有人"])
        self.assertEqual(align(prompt, "白云苍狗前路有人今日清晨"),"白云苍狗")
        self.assertIsNone(align(prompt, "白云苍狗前路无声"))
        self.assertIsNone(align(prompt, "白云苍狗前路有人远山如黛前路有人"))

    @patch.dict('os.environ',V6_VERSE_MODE='anchor')
    async def test_complete_anchor_agreement(self):
        class Backend:
            tokenizer = None
            async def generate(self,req):return NS(text='春山如画')
            async def generate_many(self,reqs,**kw):
                outs=['明月入窗云游万里大江东流','明月入窗云游万里大江东流','春山如画']
                return [NS(text=s,finish_reason='stop') for s in outs]
        st = dict(prompt='＿＿＿＿。云游万里，大江东流。',kind='poem',remaining=10)
        sess = create_session_for_question(st,Backend())
        sess.record_candidate(await sess.solver.fast(sess))
        choice = await sess.solver.verify(sess)
        self.assertEqual(choice.answer,'明月入窗。云游万里，大江东流。')

    def test_all_training_roundtrips(self):
        items=Path(__file__).resolve().parents[1]/'pools/p1/train.jsonl'
        if not items.exists(): self.skipTest('No local training data')
        n=0
        for r in map(json.loads,items.read_text('utf8').splitlines()):
            if r['meta'].get('mode')!='backward_clauses':continue
            p=r['prompt']
            sizes=widths(p)
            direct=flip(r['target'],sizes[::-1])
            other=pp.reconstruct_poem(p,direct)
            self.assertNotIn('＿',other)
            q=score_inputs(p,direct)
            self.assertEqual((p,r['target']),q[0])
            if len(q)>1:
                self.assertEqual(pp.reconstruct_poem(*q[1]),other)
            n+=1
        self.assertEqual(n,1173)

    @patch.dict('os.environ',V6_VERSE_MODE='clauses')
    async def test_wrong_word_count_falls_back(self):
        class B:
            tokenizer=None
            async def generate(self,r):return NS(text="白云苍狗山河")
            async def generate_many(self,reqs,**kw):
                self.asserts=[r.prompt for r in reqs]
                return [NS(text=s,finish_reason='stop') for s in ['甲乙丙丁戊己庚','山河白云苍狗','雨']]
        b=B()
        st=dict(prompt='＿＿＿＿，＿＿。前路有人。',kind='poem',remaining=10)
        sess=create_session_for_question(st,b)
        sess.record_candidate(await sess.solver.fast(sess))
        extra=await sess.solver.verify(sess)
        self.assertEqual(extra.answer,'白云苍狗，山河。前路有人。')
        self.assertIn('最后一个缺句',b.asserts[0])
        self.assertEqual(len(extra.meta['candidates']),1)
        self.assertEqual(len(extra.meta['origins']['白云苍狗山河']),2)

    def test_grid_rules(self):
        a=[[1,0,0],[1,0,0],[0,3,0]]
        b=[[0,1,0],[0,0,0],[1,1,0]]
        c=[[0,0,0],[2,0,3],[3,0,3]]
        def grav(g):return [sorted(x,reverse=True) for x in g]
        z=solve_arc_cpu([(a,grav(a)),(b,grav(b))],c,180)
        self.assertIsNotNone(z)
        self.assertEqual(z['output'],[[0,0,0],[2,3,0],[3,3,0]])

    def test_only_one_rule_example_abstains(self):
        from harness.arc_v6 import added_solver
        self.assertIsNone(added_solver([([[0]],[[1]])],[[2]]))

if __name__=='__main__':unittest.main()
