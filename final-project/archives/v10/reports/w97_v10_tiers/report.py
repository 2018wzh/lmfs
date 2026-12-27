import json,math,collections
from pathlib import Path as P
def read(p):return json.loads(P(p).read_bytes())
def rows(p):return list(map(json.loads,P(p).read_text(encoding='utf8').splitlines()))
tiers=['direct','c1','c4']
stats=[read(t+'.summary.json') for t in tiers]
peak=collections.defaultdict(int)
for line in P('mem').read_text().splitlines():
 ts,t,m=line.split();peak[t]=max(peak[t],int(m))
assert 'own MiB 0' in P('cleanup').read_text() and 'bind OK' in P('cleanup').read_text()
l=['# W97 · V10 Final on Official Dev 28','', 'A800 80GB PCIe · 37563 · GPU 0 · seed 6101 · 28 verified Dev banks · Calib 0 · Holdout 0. One warm W94 server, loopback only.','',
'|Tier|Cards|Strict /160|Clean /160|P95 all (s)|P95 scored (s)|Peak MiB|','|---|---:|---:|---:|---:|---:|---:|']
for t,d,label in zip(tiers,stats,['1 · Direct ×4','2 · Production ×1','3 · Production ×4']):
 r=rows(t+'.graded.jsonl')
 assert len(r)==392 and len(set(x['id'] for x in r))==392 and peak[t]>0
 if t=='direct':ids={x['id'] for x in r}
 assert ids=={x['id'] for x in r}
 vals=[]
 for key in ('strict','clean'):
  counts=d[key]['counts']
  assert all(sum(x['kind']==k and x[key]=='correct' for x in r)==v for k,v in counts.items())
  v=sum(n*(30 if k in ('code','cast') else 20) for k,n in counts.items())/56
  assert v==d[key]['weighted']
  vals.append(f'{v:.6f} ({v/160:.2%})')
 l.append(f"|{label}|{d['n']}|{'|'.join(vals)}|{d['p95_ms']/1000:.3f}|{d['scored_p95_ms']/1000:.3f}|{peak[t]:,}|")
l+=['','|Subject|1 Strict|1 Clean|2 Strict|2 Clean|3 Strict|3 Clean|','|---|---:|---:|---:|---:|---:|---:|']
cols=[d[k] for d in stats for k in ('strict','clean')]
for k in [*cols[0]['counts'],'total','review']:
 def fmt(c):
  if k=='review':return str(c['review'])
  n,b=(sum(c['counts'].values()),392) if k=='total' else (c['counts'][k],56)
  return f'{n}/{b} ({n/b:.2%})'
 l.append('|'+('ARC' if k=='arc' else k.title())+'|'+'|'.join(map(fmt,cols))+'|')
l+=['','## W88 comparison','']
for t,d,ref,ms in zip(tiers[1:],stats[1:],[5990/56,5930/56],[5960.370,7427.086]):
 raw=read(t+'/dev_v41_summary.json')
 assert abs(d['p95_ms']-raw['final_p95_ms'])<.001
 detail=rows(t+'/dev_v41_details.jsonl')
 assert len(detail)==448 and len({x['id'] for x in detail})==448
 obj=sum(x['kind']=='object' and x['final_grade']=='correct' for x in detail)
 l.append(f"- ×{t[-1]} vs {ref:.6f} at seed 6101. Strict Δ {d['strict']['weighted']-ref:+.6f}/160, P95 Δ {(d['p95_ms']-ms)/1000:+.3f} s. Object {obj}/56 excluded. Empty {sum(not x['final'] for x in detail)}, solver errors {sum('solver_error' in x['diagnostics'] for x in detail)}, HTTP 400 count {raw['http_400_count']}.")
l+=['','Both loads scored below W88. At ×1 only Cast bank-24-14 changed from correct to wrong with the same mask. At ×4 Picture lost one, Poem two and Code one, while Math gained one. These runs cannot isolate cleanup as the cause. [W88](v10_w88_final_upgrade.md) also reported 106.071429 at ×4 with seed 6102.','',
'## Protocol','',
'- Direct used four clients, one chat completion per original prompt with unmasked images, temperature 0 and 1,024 tokens. Picture/Riddle → pic3, Cast → cast-v8, others → base_mb. One length finish. Code had 42 syntax failures and 14 zero-pass submissions. Sampled answers contained bare function bodies. No signature repair.',
'- Production used W94 solvers, protocol and backend with the archived W88 offline driver adapted to the fixed registry. Cast used two visible tiles. Differences from direct include input visibility and answer formatting as well as test-time compute.',
'- Strict counts only ev.grade correct. Review earns zero. Clean applies W91 text and vision extractors to submitted answers and regrades changed strings with the same evaluator. Weights 20 each except Code and Cast at 30. P95 uses nearest rank, HTTP time for direct and final solver time for production.',
'- Peak is sampled gjzwzh GPU 0 process memory during each tier. The automatic stop failed on a trailing CR. After verified manual SIGTERM, gjzwzh used **0 MiB** and 127.0.0.1 port **28635** passed a bind test.',
'','[Summaries, details and scripts](w97_v10_tiers/) · [Cleanup](w97_v10_tiers/cleanup)']
P('../v10_w97_v10_tiers_dev28.md').write_text('\n'.join(l)+'\n',encoding='utf8')
print('\n'.join(l[:23]))
