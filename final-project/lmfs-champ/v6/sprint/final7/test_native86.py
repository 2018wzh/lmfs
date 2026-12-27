import os,sys,unittest,time
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
os.environ['TEST_NATIVE']='native86'
from test_native import nt,ng,Fake,T
class Framed(Fake):
    async def call_generate(self,r):
        if r.regex and '<zoom>'in r.regex:
            self.calls.append(r)
            t='<zoom>'+self.action+'</zoom>'
            return NS(text=t,finish_reason='stop',token_ids=T.ids(t))
        return await super().call_generate(r)
class Tests(unittest.IsolatedAsyncioTestCase):
    async def test_schema(self):
        for action in ['X','A','F']:
            s=Framed(action)
            z=await nt.examine(s,'math',True,time.monotonic()+2,policy='schema')
            self.assertEqual(z.action,action)
            self.assertEqual(z.state,'closed')
            self.assertEqual(z.after_view,action!='X')
            self.assertEqual(s.calls[1].prompt.count(nt.VISION),1 if action=='X'else 2)
            self.assertTrue(s.calls[0].prompt.endswith('<think>\n'))
            self.assertEqual(s.calls[0].regex,'<zoom>[A-IX]</zoom>')
    async def test_free_request(self):
        s=Framed('G')
        with patch.dict(os.environ,V82_ON='1',V82_VIEW='1',V86_ASK='1',V86_PATIENT='1'):
            a=await ng.solve(s,'picture',False,'synthetic')
            self.assertEqual(a.action,'G')
            self.assertTrue(a.after_view)
            self.assertIsNone(s.calls[0].regex)
            self.assertTrue(s.calls[1].prompt.startswith(s.calls[0].prompt+'<zoom>G</zoom>'))
            self.assertEqual(a.policy,'request')
if __name__=='__main__':unittest.main()
