"""Controlled math update. Change only the short scripts, not the image or prompt."""
from train_gate import D,V,read,Checks,sha
import hashlib,random,json,tarfile,sys
from collections import Counter
def build():
    rng=random.Random(61224)
    s=V/'s1/train.jsonl'
    assert sha(s)=='fdd25d2bbd96da0e63737b289740716697a864e7f5f81bd2b6e8e8364c1c2a17'
    source=read(s)
    assert len(source)==5408 and all(x['meta']['split']=='train' for x in source)
    keyed={(r['meta']['image_sha256'],r['prompt']):r for r in source if r['kind']=='math' and r['prefix']=='[CALC]'}
    candidates=read(D/'math_verified.jsonl')
    pairs=[]
    for new in candidates:
        if new['meta']['teacher_batch']=='cf':continue
        old=keyed.get((new['meta']['image_sha256'],new['prompt']))
        if not old or new['target']==old['target']:continue
        rec=dict(old,target=new['target'],id=new['id'],meta=dict(old['meta'],verified_by='q4_math6',origin_id=old['id']))
        pairs.append((old,rec))
    assert len(pairs)>200
    switched=len(pairs)
    used={x['meta']['image_sha256'] for x,y in pairs}
    rng.shuffle(source)
    replay=[]
    for kind,n in [('arc',112),('code',90),('poem',245),('object',40),('cast',86),('riddle',50),('picture',75)]:
        replay.extend([x for x in source if x['kind']==kind][:n])
    distinct=[x for x in source if x['kind']=='math' and x['prefix']=='[MATH]' and x['meta']['image_sha256'] not in used]
    replay+=distinct[:1024-switched-len(replay)]
    pairs.extend((r,r) for r in replay)
    assert len(pairs)==1024
    rng.shuffle(pairs)
    for m in range(2):
        rows=[p[m] for p in pairs]
        check=Checks()
        items={}; c=Counter()
        for r in rows:
            assert r['meta']['split']=='train' and check.admit(r,s.parent),r['id']
            if r['image']:
                img=s.parent/r['image']
                assert img.resolve().is_relative_to(s.parent.resolve()) and sha(img)==r['meta']['image_sha256']
                items[r['image']]=img
            c[r['kind']]+=1
        dest=D/'pools'/f'm{m}'
        dest.mkdir(parents=True,exist_ok=True)
        binary=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
        file=dest/'train.jsonl'
        if file.exists():assert file.read_bytes()==binary
        file.write_bytes(binary)
        record=dict(tag=dest.name,n=len(rows),kinds=c,images=len(items),switched=switched,sha256=sha(file))
        (dest/'manifest.json').write_text(json.dumps(record,indent=2)+'\n','utf8')
        print(record,flush=True)
    for a,b in pairs:
        assert (a['prompt'],a['image'],a['prefix'])==(b['prompt'],b['image'],b['prefix'])
    # Existing S1 images are already present on L40. Read them via a separate, validated link.
if __name__=='__main__':build()
