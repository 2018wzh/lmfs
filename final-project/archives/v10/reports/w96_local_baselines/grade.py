from cards import *
from eval import eval_dev as ev
assert hashlib.sha256(Path(ev.__file__).read_bytes()).hexdigest()=='d0bca34973ce8da67ef76c6cb2e9e1e1bf536cea7f097d1f9d3084c747a9e652'
p=Path('../../../../lmfs-champ/reports/qwen4_35b_probe')
sys.path.insert(0,str(p.resolve()))
import grade_and_compare as t,grade_vision_and_merge as v
def grade(name):
 if name=='on':
  rows=[json.loads(l) for f in p.glob('*_preds.jsonl') for l in f.read_bytes().splitlines()]
 else:rows=list(map(json.loads,Path(name+'.jsonl').read_bytes().splitlines()))
 ids=set(q)
 if name=='on':ids.update(i+'#full' for i,c in q.items() if c['kind']=='cast')
 assert len(rows)==len(ids) and {r['id'] for r in rows}==ids
 pool=ev.SandboxPool()
 try:
  with open(name+'.graded.jsonl','w',encoding='utf8') as out:
   for r in rows:
    c=q[r['id'].split('#')[0]];k=r['kind']=c['kind'];s=r['content'] or ''
    a=t.strip_think_strict(s) if name=='on' else s.strip()
    b=v.extract_clean(k,s,c['prompt']) if k in ('math','picture','cast') else t.extract_clean(k,s)
    for key,ans in [('strict',a),('clean',b)]:
     r[key+'_ans']=ans
     r[key],r[key+'_reason']=ev.grade(c,ans,pool)
    print(json.dumps(r,ensure_ascii=False),file=out)
 finally:pool.close()
 for full in ([False,True] if name=='on' else [False]):
  for key in ('strict','clean'):
   z=[r for r in rows if r['kind']!='cast' or r['id'].endswith('#full')==full]
   a=[sum(r['kind']==k and r[key]=='correct' for r in z) for k in 'arc picture poem riddle math code cast'.split()]
   print(name,full,key,a,sum(a),sum(x*y for x,y in zip(a,[20]*5+[30]*2))/56,Counter(r[key] for r in z))
if __name__=='__main__':
 for name in sys.argv[1:]:grade(name)
