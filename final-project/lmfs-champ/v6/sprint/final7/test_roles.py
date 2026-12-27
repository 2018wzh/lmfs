import unittest,os,sys,asyncio
from types import SimpleNamespace as S
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent/'roles76'))
from harness.review_roles import alternative,code_roles,explicit_length,tail_lane
from contracts import prompt_protocol as pp
class TestRoles(unittest.IsolatedAsyncioTestCase):
    def test_shape(self):
        self.assertEqual(explicit_length('看图猜一个四字成语'),4)
        for q in ('四字以内','四字或五字','四个字母','没有长度要求','至少四个字'):self.assertIsNone(explicit_length(q))
    def test_code(self):
        specs=[dict(tag='C'+str(i),prompt='f',temperature=.1,max_tokens=160)for i in range(6)]
        specs.extend(dict(tag='T'+str(i),prompt='题目\n请写出3条测试')for i in range(3))
        with patch.dict(os.environ,V76_REVIEW='1',V76_CASES='1'):
            out=code_roles(specs,'题目\n'+pp.ANSWER_TRIGGER,'def f(x):return x','f')
            self.assertEqual([i for i in range(9)if out[i]!=specs[i]],[2,5,8])
            self.assertEqual(out[2]['max_tokens'],specs[2]['max_tokens'])
            for i in (2,5):self.assertTrue(out[i]['prompt'].endswith(pp.ANSWER_TRIGGER))
            self.assertIn('assert f(',out[-1]['prompt'])
            self.assertEqual(code_roles(specs,'q','<|hidden|>','f')[2],specs[2])
    def fake(self):
        async def call(reqs,**kw):
            return [S(text='符合字数',finish_reason='stop')for _ in reqs]
        return S(generation_id=1,state={'prompt':'四字成语','image':b'toy'},is_current=lambda x:x==1,opponent_active=False,
                 excluded_answers=set(),is_purged=False,is_excluded=lambda answer:False,call_generate_many=call,safe_remaining_ms=lambda:4000)
    async def test_same_and_stale(self):
        s=self.fake()
        self.assertEqual(await alternative(s,S(answer='初答'),'备选','p','picture'),'符合字数')
        s.excluded_answers={'bad'}
        self.assertEqual(await alternative(s,S(answer='初答'),'备选','p','picture'),'备选')
        s=self.fake()
        async def invalidate(reqs,**kw):
            s.opponent_active=True
            return [S(text='符合字数',finish_reason='stop')]*2
        s.call_generate_many=invalidate
        self.assertEqual(await alternative(s,S(answer='初答'),'备选','p','picture'),'备选')
    async def test_abort(self):
        s=self.fake()
        async def abort(*a,**kw):raise asyncio.CancelledError()
        s.call_generate_many=abort
        with self.assertRaises(asyncio.CancelledError):await alternative(s,S(answer='初答'),'备选','p','picture')
    async def test_suffix_alignment(self):
        s=self.fake();passed=[];trace=[]
        source='____乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥'
        seen=[]
        async def recall(reqs,**kw):
            seen.extend(reqs)
            return [S(text='甲甲甲甲'+source[4:],finish_reason='stop') for _ in reqs]
        s.call_generate_many=recall
        with patch('harness.poem_anchor.hints',return_value=['甲乙丙丁','申酉戌亥']),patch('harness.poem_anchor.interior_hint',return_value='子丑寅卯'):
            self.assertTrue(await tail_lane(s,source,lambda v,k:passed.append((v,k)),trace,{'title':[],'anchor':[]}))
        self.assertEqual(len(seen),2)
        self.assertEqual(passed,[('甲甲甲甲','anchor_tail')])
if __name__=='__main__':unittest.main()
