"""Non-destructive S2 replay and verified teammate addendum. No private grids, variants or solutions in prompts."""
import shutil
from pool import *
extra=HERE/'extra60/train.jsonl'
replay=HERE/'s2/train.jsonl'
assert v3.file_sha256(extra)=='80e10a4dc581ac2176d4834e6a17ee1617982ac696441627a21c4185fae8f11d'
assert v3.file_sha256(replay)=='95549fd9549351e1bd328f0e3cf03ad09436469c21ecef19162b4d6c3bde9d08'
g=Gate(HERE/'s3')
g.hist_images.clear()
rng=random.Random(20261224)
quota=Counter(poem=72,code=54,cast=40,math=30,arc=26,riddle=24,object=20,picture=16)
old=load(replay)
rng.shuffle(old)
for path,rs in [(extra,load(extra)),(replay,old)]:
    for r in rs:
        if path==replay and not quota[r['kind']]:continue
        assert r['meta']['split']=='train'
        if r['image']:
            f=path.parent/r['image']
            assert v3.file_sha256(f)==r['meta']['image_sha256']
            to=g.out/r['image']
            to.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,to)
        if g.add(r,'train'):
            if path==replay:quota[r['kind']]-=1
        else:assert path!=extra
assert not +quota and len(g.rows)==376
rng.shuffle(g.rows)
g.save()
