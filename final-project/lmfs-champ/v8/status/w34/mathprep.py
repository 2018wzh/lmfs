from build import *
from factory18 import sb
from fractions import Fraction
T=V/'data_prep/releases/v8ready/train'
gold={x['id']:x for x in refs('math')}
items=[x for f in sorted((T/'calculation').glob('*.jsonl')) for x in rows(f)]
random.Random(346101).shuffle(items)
out=[]
for x in items:
 y=gold[x['id']]
 assert y['input']['image']==x['image'] and x['kind']=='math'
 assert pp.build_math_calc_prompt(x['prompt'].split('\n',1)[1].rsplit('\n',1)[0])==x['prompt']
 if not safe('math',x['prompt'],x['target'],x['image']):continue
 result=sb.eval_math_calc(x['target'])
 try:
  if Fraction(str(result['result']))!=Fraction(y['final']):continue
 except (KeyError,ValueError,ZeroDivisionError):continue
 assert sha((T/x['image']).read_bytes())==Path(x['image']).stem
 x.update(final=y['final'],bank52_leakage_hits=0)
 out.append(x)
 if len(out)==1500:break
save('pool.jsonl',out)
