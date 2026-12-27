"""Equal-size continuation from S2, matched by prefix and row order. No teammate inputs."""
from pool import *
import shutil,tarfile
from collections import defaultdict
g=Gate(HERE/'control60')
g.hist_images.clear()
orig=load(HERE/'s3/train.jsonl')
assert v3.file_sha256(HERE/'s3/train.jsonl')=='982d88972f0dd9d4a012a50ed94f98e4169da992a23e2499c517eaa79aeac9d3'
rng=random.Random(20261224)
def new(r):return r['meta'].get('origin_id','').startswith('lm5_')
retained={r['id'] for r in orig if not new(r)}
assert len(retained)==282
pools=defaultdict(lambda:defaultdict(dict))
prior=load(HERE/'train.jsonl')
for r in prior:
    if r['id'] in retained or r['kind'] not in ('math','picture','arc'):continue
    if r['kind']=='picture' and '首字' in r['prompt']:continue
    k=r['image'] or r['id'].removesuffix('_grid')
    pools[r['kind']][k][r['prefix']]=r
blocked={r['image'] or r['id'].removesuffix('_grid') for r in orig if not new(r)}
allowed={}
for k,keys in {'math':{'[MATH]','[CALC]'},'picture':{'[PICTURE]'},'arc':{'[GRID]','[PROGRAM]'}}.items():
    allowed[k]=[(identity,pair) for identity,pair in pools[k].items() if identity not in blocked and keys<=set(pair)]
    rng.shuffle(allowed[k])
mapping={}
for r in orig:
    if new(r):
        q=r['meta']['origin_id']
        if q not in mapping:mapping[q]=allowed[r['kind']].pop()
        key,source=mapping[q]
        x=source[r['prefix']]
        x['meta']['group_id']='v4_control:'+key
        directory=ROOT/'datasets/v4_raw'
    else:
        x=r;directory=HERE/'s3'
    if x['image']:
        f=directory/x['image']
        assert v3.file_sha256(f)==x['meta']['image_sha256']
        dest=g.out/x['image']
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dest)
    assert g.add(x,'train'),g.dropped
assert len(mapping)==58 and [r['prefix'] for r in g.rows]==[r['prefix'] for r in orig]
g.save()
with tarfile.open(HERE/'control60.tgz','w:gz',compresslevel=1) as t:
    for name in ['train.jsonl','manifest.json',*sorted({x['image'] for x in g.rows if x['image']})]:
        t.add(g.out/name,arcname='control60/'+name)
print(v3.file_sha256(HERE/'control60.tgz'))
