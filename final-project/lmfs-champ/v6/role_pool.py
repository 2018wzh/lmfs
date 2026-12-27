"""Controlled C1 role pilot. Train-only AOT shots plus unchanged sample of P0's replay."""
from train_gate import Checks,pp,read,sha,V,D
from pathlib import Path
from collections import Counter
import random,tarfile,json
def build():
    rng=random.Random(6122411)
    fresh=[r for r in read(D/'contrast_aot/eligible.jsonl') if r['prefix']=='[CAST]']
    assert len(fresh)==90
    oldpool=D/'pools/p0/train.jsonl'
    assert sha(oldpool)=='f9374ae9b20fe7fba821c0d6ad30adeabd014c210a6b3203044f108af98dd70b'
    old=read(oldpool)
    rng.shuffle(old)
    dest=D/'pools/c1'
    checks=Checks()
    for r in fresh:assert r['meta']['split']=='train' and checks.admit(r,dest)
    selected=[]
    for k,n in [('poem',144),('picture',46),('riddle',31),('cast',40),('math',63),('code',42),('arc',40),('object',16)]:
        extras=[x for x in old if x['kind']==k][:n]
        assert len(extras)==n
        selected.extend(extras)
    assert len(selected)+len(fresh)==512
    for r in selected: assert r['meta']['split']=='train' and checks.admit(r,V/'s1')
    rows=fresh+selected
    rng.shuffle(rows)
    files={}
    for r in rows:
        if not r['image']:continue
        root=dest if r['image'].startswith('images/role/') else V/'s1'
        f=root/r['image']
        assert f.resolve().is_relative_to(root.resolve()) and sha(f)==r['meta']['image_sha256']
        files[r['image']]=f
    out=dest/'train.jsonl'
    raw=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows).encode()
    if out.exists():assert out.read_bytes()==raw
    out.write_bytes(raw)
    summary=dict(tag=dest.name,n=len(rows),kinds=Counter(x['kind'] for x in rows),images=len(files),
        new_cast=len(fresh),new_pick=0,sha256=sha(out))
    (dest/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n','utf8')
    with tarfile.open(D/'c1.tgz','w:gz',compresslevel=1) as t:
        for name,file in sorted(files.items()):t.add(file,arcname='pools/c1/'+name)
        t.add(out,arcname='pools/c1/train.jsonl')
        t.add(dest/'manifest.json',arcname='pools/c1/manifest.json')
    print(summary,sha(D/'c1.tgz'))
if __name__=='__main__':build()
