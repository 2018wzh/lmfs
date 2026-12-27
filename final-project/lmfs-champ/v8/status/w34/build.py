import sys,collections,re,random,json,hashlib
from pathlib import Path
sys.path.insert(0,'scripts')
from factory18 import V,pp,row,sha,safe,idx,check_file_leakage,dump,refs,rows
D=V/'status/w34'
def save(name,a):
 random.Random(346101).shuffle(a)
 b=''.join(dump(x)+'\n' for x in a).encode()
 audit=check_file_leakage(name,list(map(json.loads,b.splitlines())),idx)
 assert not audit['bank52_leakage_hits'] and len(set(x['id'] for x in a))==len(a)
 print(name,len(a),audit['bank52_leakage_hits'],sha(b))
 (D/name).write_bytes(b)
a={x['id']:x for x in refs('riddle')}
pool={}
def add(i,p,t,src):
 q=p.removeprefix('[RIDDLE]').strip().removesuffix('只写简短答案。').strip()
 p=pp.build_riddle_prompt(q)+'\n只输出最简答案。'
 if not (1<=len(t)<=12 and re.search('[一-鿿]',q) and not re.search(r'[\s，。；：！？、,;:!?（）()]',t) and safe('riddle',q,t) and safe('riddle',p,t)):return
 pool.setdefault(re.sub(r'\W','',q),{}).setdefault(t,dict(id=i,prefix='[RIDDLE]',kind='riddle',prompt=p,target=t,image='',source=src,bank52_leakage_hits=0))
for x in rows(V/'status/ecnu_candidates.jsonl'):
 if x['kind']=='riddle' and x.get('bank52_leakage_hits')==0 and x['verification']=='answer_match_explanation_pending' and x['id'] in a and x['answer']==x['expected']==a[x['id']]['final']:
  y=a[x['id']]
  if x['prompt'].split('\n忽略原题输出格式。')[0].strip()==y['input']['prompt'].strip():add(x['id'],y['input']['prompt'],x['answer'],'matched')
for x in a.values():
 if '独立程序' in x['verification']:add(x['id'],x['input']['prompt'],x['final'],'verified')
for x in rows(V/'data/teammate_admitted/riddle.jsonl'):
 assert x['source']=='B06' and x['bank52_leakage_hits']==0
 add(x['id'],x['prompt'],x['target'],'B06')
out=[next(iter(v.values())) for v in pool.values() if len(v)==1]
print(collections.Counter(x['source'] for x in out))
save('rid.jsonl',out)

