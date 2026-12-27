"""Materialize pilot expert sets from accepted train-only sources under data/."""
from pathlib import Path
import json,hashlib,random
root=Path('data')
def read(p,sha):
    raw=Path(p).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha: raise ValueError(p)
    return [json.loads(s) for s in raw.decode().splitlines()]
train=read(root/'train.jsonl','d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301')
dev=read(root/'dev.jsonl','fcf75e9782077486a84d4c59594e68bb082078e2e46299dc38f3a6c27eaecf49')
sources={r['id']:r for r in train}
def accepted(tag):
    report=json.loads(Path(tag+'_audit.json').read_text())
    rows=read('en.jsonl' if tag=='teacher' else tag+'.jsonl',report['sha256'])
    for r in rows:
        parent=sources[r['meta']['origin_id']]
        assert r['kind']==parent['kind'] and r['image']==parent['image']
    return rows
def group(r):
    return (r['kind'],r['meta'].get('image_sha256') if r['kind']=='math' else r['meta'].get('origin_id',r['id']).removesuffix('_grid'))
holdout={group(r) for r in dev}
math=accepted('teacher')
arcs={}
for row in accepted('arc')+accepted('arc_guided'):
    arcs.setdefault(group(row),row)
data={'math':math,'arc':list(arcs.values())}
data['control']=data['math']+data['arc']
for name,rows in data.items():
    assert rows and not {group(r) for r in rows}&holdout
    assert len(set(r['id'] for r in rows))==len(rows)
    assert len(set((r['prompt'],r['target']) for r in rows))==len(rows)
    random.Random(20261223).shuffle(rows)
    file=root/(name+'_v5.jsonl')
    file.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    print(file,len(rows),hashlib.sha256(file.read_bytes()).hexdigest())
