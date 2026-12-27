from grade import *
from math import ceil
L=Path('../../../../lmfs-champ/v8/status/ecnu_ledger.json')
calls={k:v for k,v in json.loads(L.read_bytes())['calls'].items() if v.get('phase')=='w95'}
def rt(r):
 u=r['usage']
 return (u.get('completion_tokens_details') or {}).get('reasoning_tokens',u.get('reasoning_tokens'))
def fee(v):return sum(x['upper'] for x in v if x['state']=='success')
def table(rows):
 return ['|'+'|'.join(map(str,x))+'|' for x in [rows[0],['---']+['---:']*(len(rows[0])-1),*rows[1:]]]
kinds='ARC Picture Poem Riddle Math Code Cast'.split()
scores=[['Run','Grade']+kinds+['Correct','Weighted /160','Δ vs OFF']]
stats=[['Run','Input','Output','Total','Reasoning','Nonzero','P95 s','Length','Empty','Reviews S/C','429','Credits']]
seen=set();base_scores={}
for n in ['ecnu-max-off','ecnu-plus-off']+names:
 off=n.endswith('-off')
 if not Path(n+'.graded.jsonl').exists():grade(n)
 rows=read(n+'.graded.jsonl')
 assert len(rows)==392 and set(q)=={r['id'] for r in rows}
 model,tag=n.rsplit('-',1)
 for g in ['grade','clean_grade']:
  a=[sum(r['kind']==k.lower() and r[g]=='correct' for r in rows) for k in kinds]
  t=sum(x*y for x,y in zip(a,[20]*5+[30]*2))/56
  if off:base_scores[model,g]=t
  scores.append([n,'Strict' if g=='grade' else 'Clean',*[f'{x}/56 ({x/56:.2%})' for x in a],f'{sum(a)}/392 ({sum(a)/392:.2%})',f'{t:.4f} ({t/160:.2%})',f'{t-base_scores[model,g]:+.4f}' if not off else '—'])
 if off:continue
 for r in rows:
  v=calls[r['key']]
  assert (v['model'],v['tag'],v['id'],v['state'])==(model,tag,r['id'],'success')
  seen.add(r['key'])
 vs=[v for v in calls.values() if v['tag']==tag]
 stats.append([n,*[sum(r['usage'][k+'_tokens'] for r in rows) for k in ['prompt','completion','total']],sum(map(rt,rows)),sum(rt(r)>0 for r in rows),f"{sorted(r['seconds'] for r in rows)[ceil(.95*392)-1]:.3f}",sum(r['finish']=='length' for r in rows),sum(not r['answer'] for r in rows),'/'.join(str(sum(r[g]=='review' for r in rows)) for g in ['grade','clean_grade']),sum(v['state']=='429' for v in vs),f'{fee(vs):.6f}'])
probe=[['Parameters','Max 09 / 10','Plus 09 / 10']]
for k,label in [('on','enable_thinking=true'),('budget','+ thinking_budget=256'),('low','enable_thinking=true + reasoning_effort=low'),('high','enable_thinking=true + reasoning_effort=high'),('enabled','thinking.type=enabled'),('cap','thinking.type=enabled + thinking_budget=32')]:
 line=[label]
 for m in ['ecnu-max','ecnu-plus']:
  a=sorted(read(m+'-probe'+k+'.jsonl'),key=lambda r:r['id'])
  assert [r['id'] for r in a]==['bank-01-09','bank-01-10']
  seen.update(r['key'] for r in a)
  line.append(' / '.join(str(rt(r)) for r in a))
 probe.append(line)
assert seen=={k for k,v in calls.items() if v['state']=='success'} and len(seen)==1200
assert not any(v['state']=='reserved' for v in calls.values())
vs=list(calls.values())
lines=['# W95 · ECNU thinking on Official Dev 28','','**Max ON leads at 145.0000 Strict and 145.5357 Clean.** Plus high and low tie at 308 Strict correct. High gains six Code answers but loses six elsewhere, gaining 0.8929 weighted. Clean favors low by 0.8929.', '',
'Plus high used 21.36% more reasoning tokens than low. Paired counts rose on 296 questions, fell on 89 and tied on 7 (median change +51.5). This supports a behavioral difference on Dev. Max high used fewer reasoning tokens than low on both probes, so only default ON was run.', '',*table(scores),'',
'W89 OFF checkpoints re-used. Strict uses original answers. Clean applies W91 extract_clean (including full-image Cast candidate extraction) before the same ev.grade. W89 Plus replay matches all 392 W91 cleaned strings and grades. Only correct earns points. First five subjects weigh 20 each, Code and Cast 30 each.',
'','## W95 usage','',*table(stats),'',
f"24 probe calls cost {fee([v for v in vs if v['tag'].startswith('probe')]):.6f}. Total estimated {fee(vs):.6f} credits, ledger upper {sum(v['upper'] for v in vs):.6f}. Attempts {dict(Counter(v['state'] for v in vs))}. W89 rates per million adjusted tokens (input − 0.9 × cached + 4 × output) are 300 Max and 80 Plus. No invoice verification. P95 uses nearest rank for successful HTTP attempts, excluding backoff. Reasoning is included in output.",
'','## Paired Math probe · reasoning tokens','',*table(probe),'',
'Same bank-01-09 and bank-01-10 for both models. Max ON uses thinking.type=enabled. Plus uses the low and high rows exactly. All requests use max_tokens=4096, original prompts and original unmasked image_url where supplied. Workers Max 4 and Plus 6. The 32-token cap was exceeded. Two samples cannot establish independent server tiers.',
'','W83 cards loader with relocated paths, 28 SHA-256 checked Dev banks, Object excluded. W89 evaluator SHA-256 verified. Calib 0, Holdout 0, local GPU 0, SSH 0. [Checkpoints and scripts](w95_ecnu_thinking/).']
print('\n'.join(lines))
Path('../v10_w95_ecnu_thinking_dev28.md').write_text('\n'.join(lines)+'\n','utf8')
