import json,collections
from pathlib import Path as P
def load(t):
 return {x['id']:x for x in map(json.loads,open(t+'/dev_v41_details.jsonl')) if x['kind']!='object'}
for t,b in [('c1','../w88/A'),('c4','../w88/B')]:
 if not P(t+'/dev_v41_summary.json').exists():continue
 old,new=load(b),load(t)
 assert len(old)==392 and old.keys()==new.keys()
 d=[]
 for i,x in new.items():
  y=old[i]
  if (x['final_grade']=='correct')!=(y['final_grade']=='correct'):
   d.append(dict(id=i,kind=x['kind'],before=y['final_grade'],after=x['final_grade'],same_mask=x['diagnostics'].get('masked_image_sha256')==y['diagnostics'].get('masked_image_sha256')))
 P(t+'.paired.json').write_text(json.dumps(d,indent=2))
 print(t,collections.Counter((x['kind'],x['after']=='correct',x['same_mask']) for x in d))
 a=json.load(open(t+'/dev_v41_summary.json'))
 print({k:a[k] for k in ['error_tag_counts','calib_requests','locked_holdout_requests','final_points']})
 assert a['calib_requests']==a['locked_holdout_requests']==0
