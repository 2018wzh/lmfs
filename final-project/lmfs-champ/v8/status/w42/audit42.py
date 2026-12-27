from factory18 import *
from w4gate import T
from tokenizers import Tokenizer
from collections import Counter
d=V/'status/w42'
tok=Tokenizer.from_file(str(d.parent/'w41/tokenizer.json'))
a=list(rows(d/'pool.jsonl'))
src={x['id']:x for x in rows(d/'checked.jsonl')}
assert len(a)==len(set(x['id'] for x in a))
groups=[[],[]]
for x in a:
 k=x['id'];s=src[k]
 assert x['prompt']==s['prompt'] and x['final']==s['final'] and x.get('image')==s.get('image')
 assert x['replay']==s['ok'] and (not s['ok'] or x['target']==s['draft'])
 if not safe('math',x['prompt'],x['target'],x.get('image','')):continue
 ids=tok.encode(x['target'],add_special_tokens=False).ids
 for i,t,p in x['top']:
  assert ids[i] in t and len(t)==len(p) and 2<=len(t)<=5 and all(math.isfinite(l) for l in p)
 groups[int(x['replay'])].append(dict(x,bank52_leakage_hits=0))
print('eligible',list(map(len,groups)))
n=min(500,*map(len,groups))
assert n>=400
a=groups[0][:n]+groups[1][:n]
random.Random(42).shuffle(a)
p=d/'math_mopd_v9.jsonl'
p.write_bytes(''.join(dump(x)+'\n' for x in a).encode())
a=list(rows(p))
hits=check_file_leakage(p.name,a,idx)['bank52_leakage_hits']
print('bank52_leakage_hits',hits,'sha256',sha(p.read_bytes()))
assert hits==0
print(len(a),sum(bool(x.get('image')) for x in a),sum(len(x['top']) for x in a),sum(len(tok.encode(x['target'],add_special_tokens=False).ids) for x in a))
print(Counter(len(t) for x in a for _,t,_ in x['top']))
