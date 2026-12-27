"""Prepare de-identified cue strings from the separate 305-text training corpus only."""
import hashlib,json,random
from public305 import D,V,pp,sha,read
root=D/'pools/p305'
assert sha(root/'train.jsonl')=='2bf02ba1befbfbbbb70468dc24a99db1ca4819c2f395796e67dcc57452107ee5'
examples=read(root/'train.jsonl')
book=json.loads((V/'raw/shijing.json').read_text('utf8'))
raw={pp.strip_non_cjk(''.join(b['content'])):b for b in book}
assert len(raw)==305
seed=random.Random(6305)
jobs=[]
targets=[]
for txt,b in raw.items():
    cues=[r for r in examples if r['kind']=='poem' and r['target']==txt and r['meta']['mode']=='fragment']
    assert len(cues)==7
    for x in cues:
        cue=x['prompt'].split('“')[1].split('”')[0]
        assert 4<=len(cue)<=12 and cue in txt
        jobs.append(dict(id=x['id'],cue=cue))
        targets.append(dict(id=x['id'],title=b['title'],group=x['meta']['group_id'],first=txt[:6],n=len(cue)))
seed.shuffle(jobs)
(root/'teacher_cues.json').write_text(json.dumps(jobs,ensure_ascii=False),'utf8')
(root/'cue_labels.json').write_text(json.dumps(targets,ensure_ascii=False),'utf8')
print(len(jobs),sha(root/'teacher_cues.json'))
