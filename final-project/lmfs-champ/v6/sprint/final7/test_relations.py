"""Check complete demonstration consistency, ambiguity and held training tasks."""
from pathlib import Path
import random,unittest,sys,time,json,collections,statistics
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'matrix72'))
import arc_objects as obj
from grade_aux import src,arc,targets,SandboxPool
def run(x,q):
    return obj.learn(x,q,time.monotonic()+.20)
class Test(unittest.TestCase):
    def test_runs(self):
        def dup(x,ns):return [list(row) for row,n in zip(x,ns)for _ in range(n)]
        a=[[1,0,1],[2,0,2],[0,0,9]]
        b=[[2,3,4],[1,2,1],[8,8,8]]
        c=[[4,2,0],[1,7,0],[3,4,2]]
        examples=[(dup(a,[2,1,3]),a),(dup(b,[1,3,1]),b)]
        self.assertEqual(run(examples,dup(c,[3,2,4]))['output'],c)
        self.assertIsNone(run(examples[:1],c))
        self.assertIsNone(run(examples+[(examples[0][0],b)],c))
        self.assertIsNone(obj.learn(examples,c,time.monotonic()-1))
    def test_rank(self):
        def sample(v,order):
            a=[[0]*9 for i in range(6)];b=[r[:]for r in a]
            for i,n in enumerate(order):
                for j in range(n):
                    a[j][i*3]=v
                    b[j][i*3]=sorted(order).index(n)+1
            return a,b
        examples=[sample(8,[1,2,4]),sample(4,[5,1,2]),sample(9,[1,3,5])]
        x,y=sample(3,[4,6,2]);r=run(examples,x)
        self.assertIsNotNone(r)
        self.assertEqual(r['output'],y)
    def test_random(self):
        rng=random.Random(1710)
        for _ in range(24):
            sample=lambda:[[rng.randrange(4)for j in range(8)]for i in range(8)]
            self.assertIsNone(run([(sample(),sample())for _ in range(3)],sample()))
    def test_colors(self):
        a=[[1,2],[0,3]]
        self.assertIsNone(run([(a,a),(a,a)],[[21]]))
        self.assertIsNone(run([([],a),(a,a)],a))
def study():
    refs={k:r for k,r in src().items() if r['prefix']=='[PROGRAM]'}
    with SandboxPool(1)as sb:labels=targets(refs,sb)
    c=collections.Counter();cost=[]
    for uid,(pairs,test,y)in labels.items():
        start=time.monotonic()
        prediction=obj.solve_arc_cpu(pairs,test,180)
        cost.append((time.monotonic()-start)*1000)
        if not prediction:c['abstain']+=1;continue
        key='new'if prediction['rule'].startswith('object_relation_')else'previous'
        c[key+'_hit'if prediction['output']==y else key+'_miss']+=1
    report=dict(scope='Admitted training PROGRAM inputs. Local target functions must pass all demonstrations.',tasks=len(labels),result=c,p95_ms=sorted(cost)[56],max_ms=max(cost))
    print(report)
    (D/'arc_train_audit.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    if '--audit'in sys.argv:study()
    else:unittest.main()
