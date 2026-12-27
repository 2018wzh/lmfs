"""Verify the transferred set and create a single 32-step MB continuation script."""
from pathlib import Path
import os,hashlib,json,zipfile
Z=Path(__file__).resolve().parent
D=Z.parent
h=lambda b:hashlib.sha256(b).hexdigest()
def prepare():
    os.umask(0o077)
    assert __debug__
    m=Z/'ptdata'
    rows=(Z/'transfer77.jsonl').read_bytes()
    assert h(rows)=='b988f7a91a6da70ea63b18bc7b188ff01318f60195a53a4b32f932cc9aafc11f'
    assert h((Z/'picture_train.zip').read_bytes())=='ece56d0f731e098f5f0ad6935ff44fa07317896cf349db6969fbe94b725f52e1'
    data=list(map(json.loads,rows.splitlines()))
    assert len(data)==len({r['id']for r in data})==256
    assert sum(x['kind']=='picture'for x in data)==128
    base=D/'teaching_pair/qwen4'
    images={}
    with zipfile.ZipFile(Z/'picture_train.zip')as z:
        for r in data:
            assert r['meta']['split']=='train'and not r['meta'].get('diagnostic_only')
            if not r.get('image'):continue
            name=r['image']
            target=m/name
            assert target.resolve().is_relative_to((m/'images').resolve())and not target.is_symlink()
            if r['kind']=='picture':
                assert r['meta']['role']in ('protect_mb','pt_gain','agreement')
                b=z.read(name)
            else:
                assert (base/name).resolve().is_relative_to((base/'images').resolve())
                b=(base/name).read_bytes()
            images[name]=h(b)
            assert h(b)==r['meta']['image_sha256']
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert target.read_bytes()==b
            else:
                with target.open('xb')as f:f.write(b)
    if not (m/'train.jsonl').exists():(m/'train.jsonl').write_bytes(rows)
    assert rows==(m/'train.jsonl').read_bytes()
    d=hashlib.sha256(b'train.jsonl\0'+hashlib.sha256(rows).digest())
    for name,k in sorted(images.items()):d.update(name.encode()+b'\0'+bytes.fromhex(k))
    assert len(images)==122 and d.hexdigest()=='441dc61f3f30b5e7ee3d5339a587bc19d1f0a5e97cfc5c86a2c2b33c26ad0996'
    print('verified',d.hexdigest())
    b=(Z/'fit73.sh').read_bytes()
    assert h(b)=='ada20f9561f366a33a2b340447e77777b821a9e3b5e17faf1557b68e38499605'
    s=b.decode()
    s=s[:s.index('case "$1"')]+'kind=picture;job=z7pt\n'+s[s.index('test ! -e "$job"'):]
    s=s[:s.index("if kind=='script':")]+s[s.index("with (p/'study.json')"):]
    s=s.replace('91268055040','75161927680').replace('vh71/','mb/').replace('ed823f80581091623e377d12ed2c519fb8b48ee35ba179d8413a01c3ac6fefa8','900fa3e4fbf3a621d760259768f0561c1c02b19fa7e92fea29b8efd80dd31ffe')
    s=s.replace('data=final7/lessons/$kind','data=final7/ptdata')
    s=s.replace('../env/bin/python -B final7/prepare_lessons.py','../env/bin/python -B final7/pt_stage.py')
    s=s.replace('{"math":1.2}','{"math":1.2,"picture":1.4}').replace('--lr 6e-6','--lr 5e-6')
    s=s.replace("meta=json.load(open('final7/lessons/manifest.json'))['arms'][kind]","meta={'dataset':'"+d.hexdigest()+"'}")
    s=s.replace("r['step']==64","r['step']==32").replace("len(steps)==64","len(steps)==32").replace('len(set(ids))==512','len(set(ids))==256').replace('in steps)/64','in steps)/32')
    script=Z/'fitpt.sh'
    if script.exists():assert script.read_text()==s
    else:
        with script.open('x',newline='\n')as f:f.write(s)
    print('recipe',h(script.read_bytes()))
if __name__=='__main__':prepare()
