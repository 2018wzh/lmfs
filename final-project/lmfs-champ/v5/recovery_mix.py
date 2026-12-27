"""Matched training-only recovery mix. Never include a Dev or check record."""
from pool import *
from collections import defaultdict
import tarfile
rng=random.Random(73002)
gate=Gate(HERE/'s2')
current=load(HERE/'s1/train.jsonl')
for x in current:
    assert x['meta']['split']=='train'
assert v3.file_sha256(HERE/'s1/train.jsonl')=='fdd25d2bbd96da0e63737b289740716697a864e7f5f81bd2b6e8e8364c1c2a17'
pool=defaultdict(list)
for k in ['long_verse','q4_text','symbols']:
    path=HERE/k/'train.jsonl'
    assert v3.file_sha256(path)==json.loads((path.parent/'manifest.json').read_text())['train']['sha256']
    for r in load(path):
        assert r['meta']['split']=='train'
        pool['new_'+r['kind']].append((k,r))
for r in current:pool[r['kind']].append(('s1',r))
avoid={r['target'] for tag in ['check','dev'] for p in [HERE,HERE/'pictures'] for r in load(p/(tag+'.jsonl')) if r['kind']=='picture'}
gate.hist_images.clear()
counts=Counter()
for k,cap in {'new_poem':1050,'poem':260,'new_code':259,'new_object':140,'new_picture':110,'arc':180,'math':220,'riddle':130,'cast':180,'picture':120,'code':50,'object':65}.items():
    group=defaultdict(list)
    rng.shuffle(pool[k])
    for d,r in pool[k]:
        group[r['meta']['group_id']].append((d,r))
    while group and counts[k]<cap:
        for key in list(group):
            d,r=group[key].pop()
            if not group[key]:del group[key]
            if k=='new_poem' and not 28<=len(r['target'])<=60:continue
            if r['kind']=='picture' and r['target'] in avoid:continue
            if r['image']:
                f=HERE/d/r['image']
                assert r['meta']['image_sha256']==v3.file_sha256(f)
                dst=gate.out/r['image']
                dst.parent.mkdir(exist_ok=True,parents=True)
                if not dst.exists():
                    import shutil
                    shutil.copyfile(f,dst)
                assert v3.file_sha256(dst)==r['meta']['image_sha256']
            if gate.add(r,'train'):counts[k]+=1
            if counts[k]>=cap:break
rng.shuffle(gate.rows)
gate.save()
print(counts)
(gate.out/'counts.json').write_text(json.dumps(counts))
with tarfile.open(HERE/'s2.tgz','w:gz',compresslevel=2) as t:
    for n in ['train.jsonl','manifest.json','counts.json',*sorted({r['image'] for r in gate.rows if r['image']})]:
        t.add(gate.out/n,arcname='s2/'+n)
print(v3.file_sha256(HERE/'s2.tgz'))
