import sys, json, hashlib, tarfile, random
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from train.build_v4_dataset import new_rows, exclusions, hit, vd, PINNED, v3
raw=here.parent/'datasets/v4_raw'
idx=raw/'bank52_exclusion_hashes.json'
assert v3.file_sha256(idx)==PINNED['v4_raw/bank52_exclusion_hashes.json']
ex=exclusions(json.loads(idx.read_text('utf8')))
ph,ih,ng=vd.load_eval_fingerprints()
assert ph and ih and ng
rows,imgs=new_rows(raw)
parts={'train':[],'dev':[],'check':[]}
seen=set()
for i,r in enumerate(rows):
    if hit(r,ex):continue
    errors=vd.validate_record(r,i+1,raw,ph,ng,set(),set(),eval_image_hashes=ih)
    if errors:
        assert all('LEAKAGE' in e for e in errors)
        continue
    key=(r['kind'],vd.norm_text(r['prompt']),vd.norm_text(r['target']))
    if key in seen:continue
    seen.add(key)
    group={'picture':r['target'],'math':imgs.get(r['image']),'arc':r['id'].removesuffix('_grid'),'riddle':r['target']}[r['kind']]
    h=int(hashlib.sha256(group.encode()).hexdigest(),16)%10
    parts['dev' if h==0 else 'check' if h==1 else 'train'].append(r)
for part,rs in parts.items():
    random.Random(20261223).shuffle(rs)
    print(part,Counter(r['kind'] for r in rs),flush=True)
    (here/(part+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),'utf8',newline='\n')
for name,keys in [('teacher',['train']),('student',['train','dev'])]:
    with tarfile.open(here/(name+'.tgz'),'w:gz') as t:
        for k in keys:t.add(here/(k+'.jsonl'),arcname=k+'.jsonl')
        for p in sorted({r['image'] for k in keys for r in parts[k] if r['image']}):t.add(raw/p,arcname=p)
