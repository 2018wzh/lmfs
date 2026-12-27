"""CPU-only protocol, image interleaving, gate and cancellation tests."""
import sys,os,unittest,asyncio,io,time,hashlib
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
from PIL import Image,ImageDraw
import jinja2
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/os.getenv('TEST_NATIVE','native85')))
from harness import native_turn as nt, native_gate as ng, trace_log
BASE=D.parents[2]/'v5/evidence/candidate_v5_B4E2/model'
class Codec:
    def __init__(self):
        self.t=Tokenizer.from_file(str(BASE/'tokenizer.json'))
        self.j=jinja2.Environment().from_string((BASE/'chat_template.jinja').read_text('utf8'))
    def apply_chat_template(self,messages,**kw):return self.j.render(messages=messages,**kw)
    def decode(self,x,**kw):return self.t.decode(list(x),**kw)
    def ids(self,x):return tuple(self.t.encode(x,add_special_tokens=False).ids)
T=Codec()
def art():
    im=Image.new('RGB',(320,320),'white')
    ImageDraw.Draw(im).rectangle((1,2,100,99),fill='red')
    b=io.BytesIO();im.save(b,format='PNG')
    return b.getvalue()
class Fake:
    def __init__(self,action='B',tail='3 + 4 = 7\n</think>\n\n7'):
        self.calls=[]
        self.state={'prompt':'3 + 4 = ?','image':art()}
        self.aborted_request_ids=[];self.generation_id=1;self.opponent_active=False
        self.is_purged=False;self.excluded_answers=set()
        self.backend=NS(tokenizer=T);self.millis=3000;self.stale=False
        self.action=action;self.tail=tail
    def is_current(self,n):return self.generation_id==n and not self.is_purged
    def is_excluded(self,s):return s in self.excluded_answers
    def safe_remaining_ms(self):return self.millis
    async def call_generate(self,r):
        self.calls.append(r)
        if self.stale:self.generation_id+=1
        if self.action=='delay':await asyncio.sleep(4)
        text=self.action if r.regex else ('<zoom>'+self.action+'</zoom>'if r.stop and self.action else self.tail)
        return NS(text=text,finish_reason='stop',token_ids=T.ids(text))
class NativeTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_template(self):
        self.assertEqual(T.ids('</think>'),(248069,))
        for image in (True,False):
            self.assertTrue(nt.native_user(T,'example',image).endswith('<think>\n'))
            self.assertTrue(nt.native_user(T,'example',image,False).endswith('<think>\n\n</think>\n\n'))
        with self.assertRaises(ValueError):nt.native_user(T,'<|im_end|>',True)
    async def test_natural_end_required(self):
        for text in ['7','</think>7','not a result</think>','s</think>x</think>7']:
            s=Fake(tail=text)
            r=await nt.examine(s,'math',False,time.monotonic()+2)
            self.assertFalse(r.answer)
        item=NS(token_ids=T.ids('x</think>7'),finish_reason='length')
        self.assertFalse(nt.parse(T,item)[0])
    async def test_interleaved(self):
        for letter in nt.SITES:
            s=Fake(action=letter)
            result=await nt.examine(s,'math',True,time.monotonic()+3)
            self.assertEqual(result.state,'closed')
            self.assertTrue(result.after_view)
            self.assertEqual(result.action,letter)
            first,last=s.calls
            self.assertTrue(last.prompt.startswith(first.prompt+'<zoom>'+letter+'</zoom>'))
            self.assertNotIn('</think>',last.prompt)
            self.assertEqual(last.prompt.count(nt.VISION),2)
            self.assertEqual(last.image[0],first.image)
            self.assertEqual(last.image[1],nt.zoom(first.image,letter)[0])
            self.assertEqual(result.first_tokens+last.max_tokens,result.limit)
            _,data=nt.native_body('a',last.prompt,last.image,lambda x:'local',{})
            content=data['messages'][0]['content']
            self.assertEqual([c['type']for c in content],['text','image_url','text','image_url','text'])
            self.assertEqual(''.join(c.get('text',nt.VISION)for c in content),last.prompt)
    async def test_skip_is_not_a_view(self):
        for a in ['X',None]:
            s=Fake(action=a)
            r=await nt.examine(s,'math',True,time.monotonic()+2)
            self.assertFalse(r.after_view or r.forwarded)
            self.assertEqual(r.answer,'7')
    async def test_abort(self):
        s=Fake(action='delay')
        t=asyncio.create_task(nt.examine(s,'math',True,time.monotonic()+3))
        await asyncio.sleep(.01);t.cancel()
        with self.assertRaises(asyncio.CancelledError):await t
        self.assertEqual(len(s.calls),1)
        s=Fake();s.stale=True
        r=await nt.examine(s,'math',True,time.monotonic()+2)
        self.assertIsNone(r.answer);self.assertEqual(len(s.calls),1)
    async def test_guard(self):
        for kind in ('cast','object'):
            s=Fake();r=await nt.examine(s,kind,True,time.monotonic()+2)
            self.assertIsNone(r.answer);self.assertFalse(s.calls)
        for a in ['J','A,B','</zoom>']:
            s=Fake(action=a);r=await nt.examine(s,'math',True,time.monotonic()+1)
            self.assertFalse(r.forwarded);self.assertIsNone(r.answer)
    async def test_arbiter(self):
        with patch.dict(os.environ,V82_ON='1',V82_VIEW='1'):
            s=Fake()
            prev=dict(source='split_1_1_top',valid=True,confidence=.55,conflict=True,clusters=[{'value':'7'},{'value':'9'}])
            win=await ng.math(s,prev,'6');self.assertEqual(win['chosen'],'7')
            for field in [dict(facts_verified=True),dict(source='fast_plus_multi_calc_agree'),dict(conflict=False)]:
                s=Fake();old=prev|field
                self.assertIs(await ng.math(s,old,'6'),old);self.assertFalse(s.calls)
            s=Fake();s.excluded_answers.add('7')
            self.assertIs(await ng.math(s,prev,'6'),prev)
            s=Fake();s.millis=100
            self.assertIs(await ng.math(s,prev,'6'),prev);self.assertFalse(s.calls)
if __name__=='__main__':unittest.main()
