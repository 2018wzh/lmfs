"""P305T is in the same separately reported, already-seen full-book regime as P305."""
from train_gate import *
from collections import defaultdict
from engine.harness.verse_title import infer_title, full_prompt, normalize_name
import random
p=D/'pools/p305'
q=D/'pools/p305t'
q.mkdir(exist_ok=True)
assert sha(p/'train.jsonl')=='2bf02ba1befbfbbbb70468dc24a99db1ca4819c2f395796e67dcc57452107ee5'
gov=Checks()
roster=read(p/'train.jsonl')
rng=random.Random(305716)
groups=defaultdict(list)
final=[]
for r in roster:
    if r['kind']!='poem':
        assert r['meta']['split']=='train'
        assert gov.admit(r,V/'s1')
        final.append(r);continue
    assert r['meta']['protocol']=='public305_recall_v1'
    name=r['meta']['group_id'].split(':',1)[1]
    assert normalize_name(name)==name,name
    if r['meta']['mode']=='title':
        assert full_prompt(name)==r['prompt']
        assert gov.admit(r,V)
        final.append(r)
    else:groups[name].append(r)
assert len(groups)==305 and all(len(v)==7 for v in groups.values())
for name,rows in groups.items():
    rng.shuffle(rows)
    for i,r in enumerate(rows):
        if i<4:
            cue=r['prompt'].split('“')[1].split('”')[0]
            rep=dict(r,id='title_'+r['id'],prompt=infer_title(cue),target=name,meta=dict(r['meta'],mode='name'))
        else:rep=r
        assert gov.admit(rep,V)
        final.append(rep)
assert len(final)==3072 and len({r['id'] for r in final})==len(final)
rng.shuffle(final)
b=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in final).encode()
f=q/'train.jsonl'
if f.exists():assert f.read_bytes()==b
f.write_bytes(b)
info=dict(n=len(final),regime='public305_known_text_not_title_holdout',groups=len(groups),
          modes=Counter(r['meta']['mode'] for r in final if r['kind']=='poem'),sha256=sha(f))
(q/'manifest.json').write_text(json.dumps(info,indent=2)+'\n','utf8')
print(info)
