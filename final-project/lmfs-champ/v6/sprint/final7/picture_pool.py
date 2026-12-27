"""Strictly training-only, deduplicated images for P305T/MB and blind teacher comparison."""
from pathlib import Path
from hashlib import sha256
import sys,zipfile,json,collections,random
D=Path(__file__).resolve().parent
V6=D.parents[1]
R=V6.parent
sys.path[:0]=[str(V6),str(R)]
from train_gate import Checks,vd
def h(b):return sha256(b).hexdigest()
def read(p,pin):
    b=p.read_bytes();assert h(b)==pin
    return [r for r in map(json.loads,b.splitlines())if r['kind']=='picture']
def run():
    g=Checks();files={};prompts=[];refs=[];used=set()
    pools={'p305t':read(V6/'pools/p305t/train.jsonl','03310bb235ea2aa6e980e983b78d2aba95de5ba93bb6c2394f11afdcf7c08af8'),
        'gen2_a':read(D.parent/'poetry/gen2_a/train.jsonl','397535cbec7c845af7984f895cf70308105d69545c25e1e193873675fa705b11'),
        'mb':read(D.parent/'teaching_pair/qwen4/train.jsonl','54de7be6938eca26dee3d1a4b18b9c19ad5ce8d098087ce604eaa2d2fb9b34e7')}
    known={key:{row['meta']['image_sha256']for row in rows}for key,rows in pools.items()}
    bases=[(R/'v5/train.jsonl','d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301',R/'datasets/v4_raw'),
           (R/'v5/pictures/train.jsonl','6c2e512c87611b402c35fa411fb76e7ce769419c4e4cf7f2aaaad9a0460b98ae',R/'v5/pictures')]
    reject=collections.Counter()
    for path,sig,base in bases:
        for row in read(path,sig):
            assert row['kind']=='picture'and row['prefix']=='[PICTURE]' and row['prompt'].startswith('[PICTURE]\n')
            m=row['meta'];assert m.get('split','train')=='train'
            assert (m['source']=='v4_picture_rebus'and m.get('visual_verified')) or (m['source']=='v5_original' and m['split']=='train')
            f=base/row['image'];assert f.resolve().is_relative_to((base/'images').resolve())
            b=f.read_bytes()
            key=h(b);px=vd.pixel_hash(b)
            assert key==m['image_sha256']
            if px in used:reject['duplicate']+=1;continue
            if {key,px}&g.im:reject['image_gate']+=1;continue
            m.update(split='train',group_id=m.get('group_id','train_picture:'+key[:32]))
            if not g.admit(row,base):reject['gate']+=1;continue
            used.add(px)
            uid=key[:24]
            name='images/'+uid+'.png'
            files[name]=b
            prompts.append(dict(id=uid,prompt=row['prompt'].split('\n',1)[1],image=name))
            refs.append(dict(id=uid,reference=row['target'],source=m['source'],family=m.get('archetype',m.get('subtype')),
                             seen=[k for k,v in known.items()if key in v],sha=key,split='train'))
    assert len(refs)==len(prompts)==len(files)>200
    random.Random(22151).shuffle(prompts)
    files['inputs.json']=json.dumps(prompts,ensure_ascii=False).encode()
    p=D/'picture_train.zip'
    with zipfile.ZipFile(p,'x')as z:
        for name,b in files.items():
            e=zipfile.ZipInfo(name,(2026,12,25,0,0,0));e.external_attr=0o100600<<16
            z.writestr(e,b,compress_type=zipfile.ZIP_DEFLATED)
    f=D/'picture_refs.jsonl'
    f.write_bytes(b''.join(json.dumps(x,ensure_ascii=False).encode()+b'\n'for x in refs))
    result=dict(scope='Training analysis only. Membership flags cover named pools only, never evidence of independence.',
                admitted=len(refs),rejected=reject,by_source=collections.Counter(r['source']for r in refs),
                last_stage_membership=collections.Counter(','.join(r['seen'])or 'none'for r in refs),sha=h(p.read_bytes()),reference=h(f.read_bytes()),bytes=p.stat().st_size)
    print(result)
    (D/'picture_manifest.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
