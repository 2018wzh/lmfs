from source import *
from eval import eval_dev as ev
import hashlib
assert hashlib.sha256(Path(ev.__file__).read_bytes()).hexdigest()=='d0bca34973ce8da67ef76c6cb2e9e1e1bf536cea7f097d1f9d3084c747a9e652'
kinds='ARC Picture Poem Riddle Math Code Cast'.split()
models=['ecnu-max','ecnu-plus']
ledger=json.loads(Path('../../status/ecnu_ledger.json').read_bytes())
calls={k:v for k,v in ledger['calls'].items() if v.get('phase')=='w89'}
results=[]
for m in models:
 rows=list(map(json.loads,Path(m+'.jsonl').read_text('utf8').splitlines()))
 if len(rows)!=392:continue
 assert set(q)=={r['id'] for r in rows}
 pool=ev.SandboxPool()
 try:
  for r in rows:
   c=q[r['id']]
   assert r['kind']==c['kind'] and calls[r['key']]['state']=='success' and r['model']==m
   r['grade'],r['reason']=ev.grade(c,r['answer'],pool)
 finally:pool.close()
 Path(m+'.graded.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),'utf8')
 a=[sum(r['kind']==k.lower() and r['grade']=='correct' for r in rows) for k in kinds]
 t=sum(x*y for x,y in zip(a,[20]*5+[30]*2))/56
 b=[v for v in calls.values() if v['model']==m]
 fee=sum(v['upper'] for v in b if v['state']=='success')
 upper=sum(v['upper'] for v in b)
 s=Counter(v['state'] for v in b)
 print(m,a,t,s,fee,upper,Counter(r['grade'] for r in rows),Counter(r['finish'] for r in rows))
 results.append((a,t,fee,upper,s,sum(r['grade']=='review' for r in rows),sum(not r['answer'] for r in rows)))
if len(results)<2:sys.exit()
assert all(not r[4]['reserved'] for r in results)
lines=['# W89 · ECNU on Official Dev 28','',
'|Subject (weight)|ecnu-max|ecnu-plus|','|---|---:|---:|']
for i,k in enumerate(kinds):
 lines.append(f'|{k} ({20 if i<5 else 30})|'+'|'.join(f'{a[i]}/56 ({a[i]/56:.2%})' for a,*_ in results)+'|')
for label,fn in [('Correct',lambda r:f'{sum(r[0])}/392 ({sum(r[0])/392:.2%})'),('Weighted',lambda r:f'**{r[1]:.4f}/160 ({r[1]/160:.2%})**'),('Review / empty',lambda r:f'{r[5]} / {r[6]}'),('Estimated credits / ledger upper',lambda r:f'{r[2]:.6f} / {r[3]:.6f}'),('HTTP 429 / other unsuccessful attempts',lambda r:f"{r[4]['429']} / {sum(r[4].values())-r[4]['success']-r[4]['429']}")]:
 lines.append('|'+label+'|'+'|'.join(map(fn,results))+'|')
lines+=['','Both accepted Poem and Picture probes (192 / 264 image tokens respectively), included once. Original prompts with image_url where supplied. Thinking disabled, max_tokens=4096.',
'W83 SHA-256 verified. runtime_v10 ev.grade + SandboxPool, strict correct only. Review earns zero.',
f"W89 usage estimate {sum(r[2] for r in results):.6f} credits using ecnu_enrich.py rates (300 / 80 per million adjusted tokens). Ledger upper {sum(r[3] for r in results):.6f}, including 50 per unresolved attempt, zero per 429. No provider invoice.",
'28 SHA-256 verified Dev banks only, Object excluded. calib_requests=0, locked_holdout_requests=0. Local GPU usage 0.',
'[Max grades](w89_ecnu_dev28/ecnu-max.graded.jsonl) · [Plus grades](w89_ecnu_dev28/ecnu-plus.graded.jsonl) · [Checkpoints and scripts](w89_ecnu_dev28/)']
assert len(lines)<=25
Path('../v10_w89_ecnu_dev28.md').write_text('\n'.join(lines)+'\n','utf8')
