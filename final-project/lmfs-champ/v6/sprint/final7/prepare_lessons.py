"""Stage from two verified training-only archives and the frozen replay assets."""
from pathlib import Path
from hashlib import sha256
import json,zipfile,os
D=Path(__file__).resolve().parent
def h(b):return sha256(b).hexdigest()
def main():
    os.umask(0o077)
    assert __debug__ and (D.parent/'teaching_pair/qwen4/train.jsonl').is_file()
    assert h((D/'grid_train.zip').read_bytes())=='d59455dfb472006b3519cf806a60ea6aae5e98168f528c2e84f95f50aed2b8ed'
    assert h((D/'lessons.zip').read_bytes())=='cf39c37be498146400217fdb659ed5015b891e6648ca745181b3b0156a9376f7'
    m=D/'lessons'
    replay=D.parent/'teaching_pair/qwen4'
    assert h((replay/'train.jsonl').read_bytes())=='54de7be6938eca26dee3d1a4b18b9c19ad5ce8d098087ce604eaa2d2fb9b34e7'
    with zipfile.ZipFile(D/'grid_train.zip')as pictures,zipfile.ZipFile(D/'lessons.zip')as l:
        assert not l.testzip() and not pictures.testzip()
        meta=json.loads(l.read('pool.json'))
        streams=[]
        for tag in ('reader','script'):
            root=m/tag
            raw=l.read(tag+'.jsonl')
            target=meta['arms'][tag]
            assert h(raw)==target['train']
            data=list(map(json.loads,raw.splitlines()))
            assert len(data)==len({r['id'] for r in data})==512
            streams.append([(r['id'],r.get('image'))for r in data])
            images={}
            for row in data:
                assert row['meta']['split']=='train' and not row['meta'].get('diagnostic_only')
                if not row.get('image'):continue
                name=row['image'];path=root/name
                assert path.resolve().is_relative_to((root/'images').resolve())
                if row['meta']['source']=='v7_generated':
                    payload=pictures.read(name)
                    assert row['kind']=='math'and row['meta']['teacher_checked']
                else:
                    assert (replay/name).resolve().is_relative_to((replay/'images').resolve())
                    payload=(replay/name).read_bytes()
                images[name]=h(payload)
                assert images[name]==row['meta']['image_sha256']
                path.parent.mkdir(parents=True,exist_ok=True)
                if path.exists():assert not path.is_symlink()and path.read_bytes()==payload
                else:
                    with path.open('xb')as f:f.write(payload)
            train=root/'train.jsonl'
            if train.exists():assert train.read_bytes()==raw
            else:
                with train.open('xb')as f:f.write(raw)
            state=sha256(b'train.jsonl\0'+sha256(raw).digest())
            for k,sig in sorted(images.items()):state.update(k.encode()+b'\0'+bytes.fromhex(sig))
            assert state.hexdigest()==target['dataset']and len(images)==390
            print(tag,len(data),len(images),state.hexdigest())
        assert streams[0]==streams[1]and h(json.dumps(streams[0]).encode())==meta['original_order']
        if not (m/'manifest.json').exists():(m/'manifest.json').write_bytes(l.read('pool.json'))
        assert (m/'manifest.json').read_bytes()==l.read('pool.json')
if __name__=='__main__':main()
