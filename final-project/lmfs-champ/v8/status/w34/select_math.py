import sys,random,json,collections
from fractions import Fraction
from pathlib import Path
sys.path.insert(0,'scripts')
from factory18 import sb,rows,check_file_leakage,idx,dump,sha,safe
D=Path('status/w34')
pool=list(rows(D/'pool.jsonl'))
outputs=list(rows(D/'greedy.jsonl'))
assert len(pool)==len(outputs)==1500
def grade(code,expected):
 r=sb.eval_math_calc(code)
 try:
  a,b=Fraction(str(r['result'])),Fraction(expected)
  return 'correct' if abs(a-b)<=max(abs(b),1)*Fraction(1,10**8) else 'wrong'
 except (ValueError,KeyError,ZeroDivisionError):return r.get('status','invalid') if 'result' not in r else 'invalid'
good,bad=[],[]
with (D/'grades.jsonl').open('w',encoding='utf8') as f:
 for x,y in zip(pool,outputs):
  assert x['id']==y['id'] and x['bank52_leakage_hits']==0
  assert Fraction(str(sb.eval_math_calc(x['target'])['result']))==Fraction(x['final'])
  status=grade(y['code'],x['final'])
  print(dump(dict(id=x['id'],grade=status,finish=y['finish'])),file=f)
  x['prefix']='[CALC]'
  (good if status=='correct' else bad).append(x)
print('grades',collections.Counter(x['grade'] for x in rows(D/'grades.jsonl')))
rng=random.Random(346101)
wrong={x['id'] for x in rows(D/'grades.jsonl') if x['grade']=='wrong'}; bad=[x for x in bad if x['id'] in wrong]; rng.shuffle(bad);rng.shuffle(good)
hard=bad[:min(3*len(good),600)]
anchor=good[:round(len(hard)/3)]
a=hard+anchor
rng.shuffle(a)
assert len(a)==len({x['id'] for x in a}) and a
b=''.join(dump(x)+'\n' for x in a).encode()
hits=check_file_leakage('math.jsonl',list(map(json.loads,b.splitlines())),idx)['bank52_leakage_hits']
assert hits==0
print('hard, replay, total, hits, hash',len(hard),len(anchor),len(a),hits,sha(b))
(D/'math.jsonl').write_bytes(b)

