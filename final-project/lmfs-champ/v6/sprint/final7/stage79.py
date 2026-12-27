"""Gate a matched 32-step verified-test study, with storage checks before launch."""
from pathlib import Path
import json,os,sys,hashlib
Z=Path(__file__).resolve().parent
D=Z.parent
def h(b):return hashlib.sha256(b).hexdigest()
def main():
    os.umask(0o077)
    assert __debug__
    raw=(Z/'cases79.jsonl').read_bytes()
    assert h(raw)=='54feb53e85bbf76c0fd62a5f87019e3422849a2c8f93dd01794485f50c5a9496'
    book=(Z/'transfer77.jsonl').read_bytes()
    assert h(book)=='b988f7a91a6da70ea63b18bc7b188ff01318f60195a53a4b32f932cc9aafc11f'
    rows=list(map(json.loads,raw.splitlines()))
    assert len(rows)==len({x['id']for x in rows})==256
    changed=0
    files={}
    target=Z/'cases79';target.mkdir(exist_ok=True)
    for r,q in zip(rows,map(json.loads,book.splitlines())):
        assert r['meta']['split']=='train'
        if r!=q:
            changed+=1
            assert q['prefix']=='[CHECK]'and r['prefix']=='[TEST]'and r['meta']['source']=='qwen4_checked_assertions'and not r.get('image')
        if not r.get('image'):continue
        name=r['image'];path=target/name
        assert path.resolve().is_relative_to((target/'images').resolve())
        p=Z/'ptdata'/name
        b=p.read_bytes()
        assert h(b)==r['meta']['image_sha256']
        files[name]=h(b);path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            with path.open('xb')as f:f.write(b)
        assert path.read_bytes()==b and not path.is_symlink()
    assert changed==64 and len(files)==122
    state=hashlib.sha256(b'train.jsonl\0'+hashlib.sha256(raw).digest())
    for k,v in sorted(files.items()):state.update(k.encode()+b'\0'+bytes.fromhex(v))
    assert state.hexdigest()=='d12b643481521db52c3812034f9f31a67dd063e389bf482ca1a91d761d8b60db'
    dest=target/'train.jsonl'
    if not dest.exists():dest.write_bytes(raw)
    assert dest.read_bytes()==raw
    src=(Z/'fitpt.sh').read_bytes()
    assert h(src)=='c7cc05c3166064cca4725a03ee866fa6ff21e05f98a3e5cfe376473a1e523690'
    script=src.decode().replace('job=z7pt','job=z7tests').replace('final7/ptdata','final7/cases79').replace('final7/pt_stage.py','final7/stage79.py')
    script=script.replace('441dc61f3f30b5e7ee3d5339a587bc19d1f0a5e97cfc5c86a2c2b33c26ad0996',state.hexdigest())
    assert 'z7pt'not in script and 'cases79' in script and 'final7/stage79.py'in script
    path=Z/'fit79.sh'
    if not path.exists():path.write_bytes(script.encode())
    assert path.read_bytes()==script.encode()
    print('preflight',state.hexdigest(),h(path.read_bytes()))
if __name__=='__main__':main()
