import json,sys
from pathlib import Path
sys.path.insert(0,'runtime/harness')
from checks_v8 import valid_short
for seed in ['6101','6102']:
 for row in map(json.loads,next(Path('w7/mb',seed,'dev28').glob('*details.jsonl')).open()):
  if row['final']:continue
  _,bank,i=row['id'].split('-')
  c=json.loads(Path('../v6_review_1224/payload/dev',bank,'cards.json').read_text())[int(i)-1]
  assert c['kind']==row['kind']
  print(seed,row['id'],[(len(r.get('text','')),valid_short(c['prompt'],r.get('text',''))) for r in row['requests']])
