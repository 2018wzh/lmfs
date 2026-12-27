from pathlib import Path
import sys,json,io,unittest,zipfile,random,statistics,collections,itertools
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'roles77'))
from numeric_evidence import inspect,median,ruled_shape,histogram
from PIL import Image,ImageDraw
def draw(h,w,step,broken=None):
    im=Image.new('RGB',(w*step+40,h*step+40),'white')
    d=ImageDraw.Draw(im)
    for i in range(h+1):d.line((20,20+i*step,20+step*w,20+i*step),'#123456',2)
    for i in range(w+1):d.line((20+step*i,20,20+step*i,20+step*h),'#123456',2)
    if broken=='edge':d.rectangle((30,19,38,23),fill='white')
    if broken=='ink':d.rectangle((25,25,33,33),fill='black')
    b=io.BytesIO();im.save(b,format='PNG');return b.getvalue()
class TestNumeric(unittest.TestCase):
    def test_independent_grid(self):
        for h,w,p in [(3,7,20),(10,4,32),(6,6,44),(2,7,40),(12,23,13)]:
            b=draw(h,w,p)
            self.assertEqual(ruled_shape(b),(h,w))
            self.assertEqual(inspect('How many unit squares does this board contain?',b,[])[1],h*w)
            self.assertIsNone(inspect('How many unit squares are shaded?',b,[]))
        self.assertIsNone(ruled_shape(draw(4,5,30,'ink')))
        self.assertIsNone(ruled_shape(draw(4,5,30,'edge')))
        self.assertEqual(inspect('How many ways can we cover the board with 2 by 1 dominoes?',draw(2,7,40),[])[1],21)
    def test_diagnostic_only(self):
        truth=json.loads((D/'early_truth.json').read_bytes())
        n=0
        with zipfile.ZipFile(D/'early.zip')as z:
            for x in json.loads(z.read('items.json')):
                t=truth[x['id']]
                v=inspect(x['prompt'],z.read(x['image']),[])
                if t['kind']=='count':
                    self.assertEqual(str(v[1]),t['value']);n+=1
                else:self.assertIsNone(v)
        self.assertEqual(n,40)
    def test_histogram(self):
        rng=random.Random(3181)
        for _ in range(180):
            nums=[rng.randint(-9,9)for _ in range(rng.randrange(8,80))]
            q=collections.Counter(nums)
            x=histogram('freq='+str(dict(q)))
            self.assertEqual(median(x),statistics.median(nums))
        a='scores=[4,5,9]\nfreq=[3,1,2]';b='counts={9:2,4:3,5:1}'
        self.assertEqual(inspect('Find the median score',None,[a,b])[1],4.5)
        self.assertIsNone(inspect('Find the median score',None,[a,b,'counts={4:7,5:2}'])[1])
        self.assertIsNone(inspect('Find the difference between the median and mean.',None,[a,b]))
    def test_flip(self):
        a='front=[5,3,1,7]\nback=[1,0,1,9]'
        for n in range(1,5):
            scores=[sum([5,3,1,7][i] if i not in q else [1,0,1,9][i]for i in range(4))for q in itertools.combinations(range(4),n)]
            self.assertEqual(inspect(f'Flip exactly {n} cards. What is the largest possible sum?',None,[a,a])[1],max(scores))
            self.assertEqual(inspect(f'Flip exactly {n} cards. What is the minimum possible sum?',None,[a,a])[1],min(scores))
        self.assertEqual(inspect('Flip at most 4 cards. What is the largest possible sum?',None,[a,a])[1],18)
        self.assertIsNone(inspect('Flip two adjacent cards. What is the largest possible sum?',None,[a,a]))
if __name__=='__main__':unittest.main()
