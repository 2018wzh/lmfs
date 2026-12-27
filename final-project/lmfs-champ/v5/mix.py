"""S1 eight-subject mix. Recheck the whole output against both frozen source fingerprints."""
import tarfile,shutil
from pool import *
from collections import defaultdict
out=HERE/'s1'
out.mkdir(exist_ok=True)
rng=random.Random(20851)
gate=Gate(out)
gate.hist_images.clear()  # source replay intentionally includes V4 train only
extra=['cast','verses','pictures','geometry','rules','replay']
def read_source(d,k):
    p=d/(k+'.jsonl')
    assert v3.file_sha256(p)==json.loads((d/'manifest.json').read_text('utf8'))[k]['sha256']
    return load(p)
avoid_ids=set()
avoid_pix=set()
avoid_groups=set()
avoid_text=set()
def mark(r):
    avoid_ids.add(r['id'])
    if r['image']:avoid_pix.add(r['meta']['image_sha256'])
    if 'group_id' in r['meta']:avoid_groups.add(r['meta']['group_id'])
    avoid_text.add((r['prompt'],r['target']))
for part in ['dev','check']:
    for d in extra:
        for r in read_source(HERE/d,part):mark(r)
    for r in load(HERE/(part+'.jsonl')):mark(r)
old=ROOT/'datasets/v4_raw'
assert v3.file_sha256(HERE/'train.jsonl')=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
seed=load(HERE/'train.jsonl')
origins={r['id'] for r in seed}
pools=defaultdict(list)
for r in seed:
    r['meta']['group_id']='v4:'+(r['meta'].get('image_sha256') or (r['id'].removesuffix('_grid') if r['kind']=='arc' else r['target']))
    pools['v4_'+r['kind']].append((r,old))
for d in extra:
    for r in read_source(HERE/d,'train'):pools[d+'_'+r['kind']].append((r,HERE/d))
seen_arc=set()
for f,j in [('en','teacher'),('arc','arc'),('arc_guided','arc_guided')]:
    p=HERE/(f+'.jsonl')
    assert v3.file_sha256(p)==json.loads((HERE/(j+'_audit.json')).read_text())['sha256']
    for r in load(p):
        origin=r['meta']['origin_id']
        assert origin in origins
        if r['kind']=='arc':
            if origin in seen_arc:continue
            seen_arc.add(origin)
        r['meta']['group_id']='v4:'+(r['meta'].get('image_sha256') or origin)
        pools['distilled_'+r['kind']].append((r,old))
caps={'verses_poem':1120,'replay_object':440,'rules_arc':240,'geometry_math':560,'v4_arc':610,'v4_math':580}
counts=Counter()
for label,rs in sorted(pools.items()):
    rng.shuffle(rs)
    # Round-robin on sources so long poems and heavily templated tasks cannot dominate.
    groups=defaultdict(list)
    for r,base in rs:groups[r['meta']['group_id']].append((r,base))
    for r,base in sorted(rs,key=lambda pair:groups[pair[0]['meta']['group_id']].index(pair)):
        if counts[label]>=caps.get(label,len(rs)):break
        if r['meta']['group_id'] in avoid_groups or r['id'] in avoid_ids or (r['prompt'],r['target']) in avoid_text:continue
        if r['image']:
            f=base/r['image']
            sha=v3.file_sha256(f)
            assert sha==r['meta']['image_sha256']
            if sha in avoid_pix:continue
            dest=out/r['image']
            assert dest.resolve().is_relative_to(out.resolve())
            dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists():shutil.copyfile(f,dest)
            assert v3.file_sha256(dest)==sha
        if gate.add(r,'train'):counts[label]+=1
    print(label,counts[label],flush=True)
rng.shuffle(gate.rows)
assert len(set(r['kind'] for r in gate.rows))==8
gate.save()
(out/'sources.json').write_text(json.dumps(counts,indent=2))
with tarfile.open(HERE/'s1.tgz','w:gz',compresslevel=2) as t:
    for name in ['train.jsonl','manifest.json','sources.json',*sorted({r['image'] for r in gate.rows if r['image']})]:
        t.add(out/name,arcname='s1/'+name)
print(v3.file_sha256(HERE/'s1.tgz'))
