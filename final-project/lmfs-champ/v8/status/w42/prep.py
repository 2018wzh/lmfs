from factory18 import *
from w4gate import T
a=list(rows(D/'math_calc_v2.jsonl'))
b=[x for p in sorted((T/'calculation').glob('*.jsonl')) for x in rows(p) if len(x['target'])<200]
random.Random(42).shuffle(b)
seen=set()
for x in b:
 if len(a)>=1800:break
 if x['prompt'] in seen or not safe('math',x['prompt'],x['target'],x['image']):continue
 seen.add(x['prompt'])
 a.append(x)
for i,x in enumerate(a):
 x.update(id=f'w42_{i}',prefix='[CALC]')
assert all(safe('math',x['prompt'],x['target'],x.get('image','')) for x in a)
print(len(a),len(b))
z=check_file_leakage('seed.jsonl',a,idx)
print(z['bank52_leakage_hits'])
assert not z['bank52_leakage_hits']
(V/'status/w42/seed.jsonl').write_bytes(''.join(dump(x)+'\n' for x in a).encode())
