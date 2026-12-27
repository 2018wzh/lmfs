"""Do not send the gold option, provenance fields or reference programs to the teacher."""
from train_gate import *
import tarfile,io,random
g=random.Random(612541);items=[];keys={}
p=D/'pools/preference/pairs.jsonl'
assert sha(p)=='d7bd14e86b54399e710a9c371a7a598ef9080aa1928dea0d30234ae78b327f1a'
with tarfile.open(D/'contrast.tgz','w:gz',compresslevel=1) as z:
    for r in read(p):
        assert r['meta']['split']=='train'
        a=[r['target'],r['rejected']]
        g.shuffle(a)
        assert a[0]!=a[1]
        q=dict(id=r['id'],question=r['prompt'],candidates=a,image=r['image'])
        if r['image']:
            image=D/'diagrams'/r['image'];assert sha(image)==r['meta']['image_sha256']
            z.add(image,arcname=r['image'])
        items.append(q)
        keys[q['id']]=dict(kind=r['kind'],winner='AB'[a.index(r['target'])])
    b=json.dumps(items,ensure_ascii=False).encode()
    head=tarfile.TarInfo('inputs.json');head.size=len(b)
    z.addfile(head,io.BytesIO(b))
(D/'contrast_keys.json').write_text(json.dumps(keys,indent=2),'utf8')
print(sha(D/'contrast.tgz'))
