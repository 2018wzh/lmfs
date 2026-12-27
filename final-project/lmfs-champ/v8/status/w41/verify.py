import json,hashlib,sys
from pathlib import Path
k=sys.argv[1]
cast=k=='cast'
n='cast_v9_contrastive' if cast else 'riddle_cot_v9'
a=json.load(open('loras/'+n+'/report.json'))
r=a['records'][0]
samples=[s for step in r['steps'] for s in step['sample_ids']]
data=[json.loads(l) for l in open('w41/'+n+'.jsonl')]
assert set(samples)<=set(x['id'] for x in data)
assert a['step']==(100 if cast else 200) and r['physical_gpu']==int(cast)
print(n,a['step'],len(samples),len(set(samples)),sum('probs' in x for x in data if x['id'] in set(samples)))
arms=[]
for suffix in ('base','new'):
 d=Path('evals/w41')/(('cast' if cast else 'rid')+suffix)
 rows=list(map(json.loads,(d/'dev28/dev_v41_details.jsonl').open()))
 assert len(rows)==56 and all(x['kind']==k for x in rows)
 arms.append({x['id']:x for x in rows})
 print(suffix,sum(x['final_grade']=='correct' for x in rows),sum(not (x['final'] or '').strip() for x in rows),len((d/'routes.log').read_text().splitlines()))
b,c=arms
assert len(b)==56 and b.keys()==c.keys()
if cast:assert all(b[i]['diagnostics']['masked_image_sha256']==c[i]['diagnostics']['masked_image_sha256'] for i in b)
print('wins losses',sum(b[i]['final_grade']!='correct' and c[i]['final_grade']=='correct' for i in b),sum(b[i]['final_grade']=='correct' and c[i]['final_grade']!='correct' for i in b))
