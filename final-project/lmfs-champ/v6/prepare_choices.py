"""Public candidate values only. Blind teacher never receives the label."""
from train_gate import *
import random
src=read(V/'geometry/train.jsonl')
pair={r['meta']['image_sha256']:r['id'] for r in src if r['prefix']=='[CALC]'}
jobs=[]
labels={}
for r in src:
    if r['prefix']!='[CHOICE]':continue
    assert r['meta']['split']=='train'
    vals=re.findall(r'[A-D]\. ([-+]?[0-9.]+)',r['prompt'])
    if len(vals)!=4 or not all(v.rstrip('.') for v in vals):continue
    assert same(r['meta']['answer'],vals[ord(r['target'])-65])
    prefix=r['prompt'].split('\nA. ')[0]
    rid=r['id']
    labels[rid]=dict(answer=r['target'],group_id=r['meta']['group_id'])
    jobs.append(dict(id=rid,header=prefix,options=vals,src=pair[r['meta']['image_sha256']],image_sha256=r['meta']['image_sha256']))
random.Random(62099).shuffle(jobs)
(D/'choice_inputs.json').write_text(json.dumps(jobs,ensure_ascii=False),'utf8')
(D/'choice_answer.json').write_text(json.dumps(labels),'utf8')
print(len(jobs),sha(D/'choice_inputs.json'))
