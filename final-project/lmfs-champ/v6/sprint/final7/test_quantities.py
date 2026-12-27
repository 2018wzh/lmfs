"""Pure synthetic fixtures and property checks; no banks or remote dependencies."""
from pathlib import Path
import sys,unittest,json,random,io,itertools
from types import SimpleNamespace
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'matrix72'))
from PIL import Image,ImageDraw
from quantities import calculate,classify,literals,opposite_marks,propose
class Test(unittest.TestCase):
    def test_unsupported(self):
        for text in ('count unit cubes in a stack','minimum moves if you may remove elements to make all equal',
                     'minimum moves to make all piles equal using adjacent transfers','沿对角线走一格，和最大是多少？',
                     'Pick the largest number in each row, sum them using distinct columns.',
                     'What is the visible surface area of these stacks of cubes?',
                     'What is the maximum sum of two adjacent cells?',
                     'minimum moves to make two piles equal by discarding cubes'):
            self.assertIsNone(classify(text),text)
    def test_tasks(self):
        self.assertEqual(classify('What is the minimum number of moves to make all stacks the same height?'),'balance')
        self.assertEqual(classify('每次搬一个方块，要使所有柱子高度相同，最少需搬几次？'),'balance')
        self.assertEqual(classify('What is the maximum product of two adjacent numbers, either horizontal or vertical?'),'max_pair_mul')
        self.assertEqual(classify('Choose the smallest number in every row. What is their sum?'),'min_row')
        self.assertEqual(classify('Start at top left and finish at lower right. Move right or down, one cell at a time. What is the minimum sum including both endpoints?'),'min_path')
    def test_match_synthetic(self):
        rows=list(map(json.loads,(D/'grids/admitted.jsonl').read_bytes().splitlines()))
        refs={x['id']:x for x in map(json.loads,(D/'grids/truth.jsonl').read_bytes().splitlines())}
        for x in rows:
            t=refs[x['id']]
            p=x['prompt'].split('\n')[1]
            if t['kind']=='path':p=p.replace('walk only','walk one cell at a time, only')
            task=classify(p)
            self.assertTrue(task,t['kind'])
            self.assertEqual(calculate(task,t['cells']),t['answer'])
    def test_moves(self):
        self.assertEqual(calculate('balance',(1,2,6,3)),3)
        self.assertIsNone(calculate('balance',(1,2,7,3)))
        self.assertEqual(calculate('balance',(4,4,4)),0)
    def test_neighbors(self):
        rng=random.Random(31240)
        for n in range(120):
            g=[[rng.randrange(-15,15)for j in range(4)]for i in range(5)]
            pairs=[(g[i][j],g[a][b])for i in range(5)for j in range(4)for a in range(5)for b in range(4)if abs(i-a)+abs(j-b)==1]
            for op,f in [('gap',lambda x,y:abs(x-y)),('add',lambda x,y:x+y),('mul',lambda x,y:x*y)]:
                for label,fn in [('max',max),('min',min)]:
                    self.assertEqual(calculate(label+'_pair_'+op,g),fn(f(x,y)for x,y in pairs))
    def test_read(self):
        self.assertEqual(literals('arr = [[2, 4],\n [5,0]]\nfor i in ran',False),{((2,4),(5,0))})
        self.assertEqual(literals('values=[1, 2, 3]\nfor i in ran',True),{(1,2,3)})
        for s in ['x=[1,2,4]*5','x=[1,b,4]','x=[1,2,3][1:]','x=[1,2,3', 'x=[1,2,3] + a','""" \nx=[1,2,3]\n"""']:
            self.assertFalse(literals(s,True),s)
    def test_marks(self):
        for h,w in [(300,300),(450,270)]:
            for bad in (False,True):
                p=Image.new('RGB',(w,h),'white');d=ImageDraw.Draw(p)
                d.rectangle([15,15,54,54],fill='green')
                d.rectangle([w-52,h-52,w-11,h-11],fill='red')
                if bad:d.rectangle([w-52,15,w-11,55],fill='red')
                b=io.BytesIO();p.save(b,format='PNG')
                self.assertEqual(opposite_marks(b.getvalue()),not bad)
    def test_disagreement(self):
        s=SimpleNamespace(state={'prompt':'minimum transfers to make the heaps equal'},opponent_active=False,safe_remaining_ms=lambda:800.,is_excluded=lambda v:False)
        orig={'chosen':'6'}
        a='h=[1,2,6,3]';b='h=[1,2,5,4]'
        self.assertIs(propose(s,orig,[a]),orig)
        self.assertIs(propose(s,orig,[a,b,a]),orig)
        self.assertEqual(propose(s,orig,[a,a])['chosen'],'3')
        s.is_excluded=lambda x:True
        self.assertIs(propose(s,orig,[a,a]),orig)
if __name__=='__main__':unittest.main()
