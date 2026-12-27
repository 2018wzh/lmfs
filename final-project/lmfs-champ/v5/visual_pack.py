"""Strip labels and metadata. Export only newly admitted training rows."""
from pathlib import Path
import json,tarfile,hashlib,io,random
p=Path(__file__).resolve().parent
entries=[]
with tarfile.open(p/'vision2.tgz','w:gz',compresslevel=2) as archive:
    for src in ['pictures','geometry','cast']:
        d=p/src
        data=(d/'train.jsonl').read_bytes()
        assert hashlib.sha256(data).hexdigest()==json.loads((d/'manifest.json').read_text())['train']['sha256']
        for line in data.decode().splitlines():
            r=json.loads(line)
            if r['prefix'] not in ('[PICTURE]','[CALC]','[CAST]'):continue
            if r['kind']=='cast' and len(r['meta']['visible_tiles']) not in (2,9):continue
            name='v5pic/'+r['id']+'.png'
            im=d/r['image']
            assert hashlib.sha256(im.read_bytes()).hexdigest()==r['meta']['image_sha256']
            archive.add(im,arcname=name)
            entries.append(dict(id=r['id'],kind=r['kind'],prompt=r['prompt'],image=name))
    random.Random(234).shuffle(entries)
    b=json.dumps(entries,ensure_ascii=False).encode()
    item=tarfile.TarInfo('requests.json');item.size=len(b)
    archive.addfile(item,io.BytesIO(b))
    print(len(entries))
