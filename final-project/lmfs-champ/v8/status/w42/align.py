import json,random,math
from verify import val,clean,Fraction
from tokenizers import Tokenizer
tok=Tokenizer.from_file('base_mb/tokenizer.json')
def enc(s):return tok.encode(s,add_special_tokens=False).ids
def align(target,raw,logs):
 ids=enc(target)
 if len(ids)>125:return []
 if not raw.strip() or raw.strip() not in ''.join(t for t,_ in logs):return []
 start=''.join(t for t,_ in logs).find(raw.strip())
 offset=0;pos=0;a=[]
 for token,alts in logs:
  if offset<start:
   offset+=len(token)
   if offset>start:break
   continue
  if pos>=len(ids):break
  d={}
  for t,l in alts:
   z=enc(t)
   if len(z)==1 and tok.decode(z)==t and math.isfinite(l):d[z[0]]=l
  if len(d)>=2 and ids[pos] in d:a.append([pos,list(d),list(d.values())])
  if enc(token)!=[ids[pos]] or tok.decode([ids[pos]])!=token:break
  pos+=1
 return a
seeds={x['id']:x for x in map(json.loads,open('w42/checked.jsonl'))}
groups=[[],[]]
for k,raw,logs in map(json.loads,open('w42/answers.jsonl')):
 x=seeds[k];ok=x.pop('ok');draft=x.pop('draft')
 t=draft if ok else clean(raw)
 if not t or val(t)!=Fraction(x['final']):continue
 a=align(t,raw,logs)
 if not a:continue
 x.update(target=t,top=a,replay=ok)
 groups[int(ok)].append(x)
print([(len(g),sum(len(x['top']) for x in g)) for g in groups])
rng=random.Random(42)
for g in groups:rng.shuffle(g)
n=min(500,*map(len,groups))
with open('w42/pool.jsonl','w') as f:
 for g in groups:
  for x in g:print(json.dumps(x,ensure_ascii=False,separators=(',',':')),file=f)
