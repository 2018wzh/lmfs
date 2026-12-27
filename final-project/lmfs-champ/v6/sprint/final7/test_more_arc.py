"""Check agreement across demonstrations and an independent synthetic test grid."""
from pathlib import Path
import sys,unittest,time,random
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'relations81'))
from harness.arc_consistency import extra
class Checks(unittest.TestCase):
    def test_count(self):
        def one(colors,pos):
            x=[[0]*8 for _ in range(5)]
            for i,c in enumerate(colors):
                for j in range(pos[i]):x[(i+j)%5][(2*i+j)%8]=c
            y=[[c]*n+[0]*(max(pos)-n)for n,c in sorted(zip(pos,colors),reverse=True)]
            return x,y
        a=one([2,3,6],[3,1,4]);b=one([6,8,4],[1,4,2]);g,y=one([7,4,8],[3,4,1])
        r=extra([a,b],g,time.monotonic()+.18)
        self.assertEqual(r['output'],y)
        self.assertIsNone(extra([a],g,time.monotonic()+.18))
        self.assertIsNone(extra([a,b,(b[0],a[1])],g,time.monotonic()+.18))
    def test_projection(self):
        x=[[0,2,0,8],[0,0,0,5],[1,3,0,0]]
        y=[[0,4,9],[3,0,0]]
        q=[[4,0,0,1],[3,7,9,8],[0,2,1,1]]
        # The first two demonstrations fit both minimum and first nonzero. They disagree on q.
        examples=[(x,[[2],[5],[1]]),(y,[[4],[3]])]
        self.assertIsNone(extra(examples,q,time.monotonic()+.18))
        examples.append(([[0,8,1],[4,2,6]],[[8],[4]]))
        r=extra(examples,q,time.monotonic()+.18)
        self.assertEqual(r['output'],[[4],[3],[2]])
    def test_inconsistent(self):
        r=random.Random(331)
        sample=lambda:[[r.randrange(5)for j in range(10)]for i in range(10)]
        for _ in range(12):
            self.assertIsNone(extra([(sample(),sample())for i in range(3)],sample(),time.monotonic()+.18))
        self.assertIsNone(extra([(sample(),sample())for i in range(3)],sample(),time.monotonic()-.1))
if __name__=='__main__':unittest.main()
