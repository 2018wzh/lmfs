import sys,os,unittest,asyncio,io
from pathlib import Path
from unittest.mock import patch
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D/'roles77'),str(D.parent/'tests')]
from test_cast_sprint import fixture,A
from harness.visual_recheck import build
def grid(color):
    im=Image.new('RGB',(360,360),color)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,119,119),'#f29bac')
    d.rectangle((120,120,239,239),'#8592ee')
    out=io.BytesIO();im.save(out,format='PNG');return out.getvalue()
class TestDetails(unittest.IsolatedAsyncioTestCase):
    async def test_original_survives(self):
        with patch.dict(os.environ,V76_CAST_DETAIL='1',V7_CAST_ALT='1'):
            im=grid('red')
            s=fixture([A]*3,image=im)
            y=await s.solver.fast(s)
            self.assertEqual(y.answer,'Alpha')
            self.assertIs(s.state['image'],im)
            self.assertEqual([v['event']for v in s.v71_log],['visual_view','visual_result'])
            self.assertEqual(s.v71_log[0]['tiles'],[1,5])
            self.assertEqual(build(im,'cast',(1,5))[0],build(grid('blue'),'cast',(1,5))[0])
    async def test_no_reveal(self):
        with patch.dict(os.environ,V76_CAST_DETAIL='1',V7_CAST_ALT='1'):
            for n,phase in [(1,'answer'),(2,'preview'),(2,'buzz')]:
                s=fixture([A]*3,image=grid('blue'),tiles=[1,5][:n],phase=phase)
                self.assertEqual((await s.solver.fast(s)).answer,'Alpha')
                self.assertFalse(hasattr(s,'v71_log'))
    async def test_changed_image(self):
        with patch.dict(os.environ,V76_CAST_DETAIL='1'):
            s=fixture([A]*3,image=grid('red'))
            async def stale(*a,**kw):
                s.state['tiles']=[1,6]
                return None
            with patch('harness.solvers.review_view',stale):
                self.assertIsNone(await s.solver.fast(s))
if __name__=='__main__':unittest.main()
