"""Pin previously accepted training-only MB rows. This exporter never reads a bank or a reference."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
import json,hashlib,collections,os
D=Path(__file__).resolve().parent
SRC=D.parent/'teaching_pair/qwen4'
x=(SRC/'train.jsonl').read_bytes()
meta=json.loads((SRC/'manifest.json').read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
assert __debug__ and sha(x)==meta['train_sha256']=='54de7be6938eca26dee3d1a4b18b9c19ad5ce8d098087ce604eaa2d2fb9b34e7'
assert meta['dataset_sha256']=='44a64110a2f0d0ba280ad623780f8b800eaf42a95ca429aff7d1fd7ae6e121a4'
assert meta['gate']==dict(checked=768,rejected=0,object_index=True,evaluation_records=0)
items=list(map(json.loads,x.splitlines()))
assert len(items)==len({r['id']for r in items})==768
def put(z,p,data):
    info=ZipInfo(p,(2026,12,24,0,0,0))
    info.external_attr=0o100600<<16
    z.writestr(info,data,compress_type=ZIP_DEFLATED,compresslevel=4)
rows=[];assets={};images={};types=collections.Counter()
for e in items:
    m=e['meta']
    assert m['split']=='train' and e.get('split','train')=='train'
    r={'key':sha(e['id'].encode()),'kind':e['kind']}
    if e.get('image'):
        assert (e['kind']=='math' and m['source']=='v6_original') or (e['kind']=='cast' and m['source'].startswith('https://raw.githubusercontent.com/wesnoth/')) or (e['kind']=='picture' and m['source'] in ('v5_original','v4_picture_rebus'))
        f=SRC/e['image']
        assert f.resolve().is_relative_to((SRC/'images').resolve())
        blob=f.read_bytes();sig=sha(blob)
        assert sig==m['image_sha256'] and sig not in images
        r['image']=sig;images[sig]=e['image']
        if e['kind']!='math':assets[sig]=blob
        else:assert f.name==sig[:24]+'.png'
    else:
        assert e['kind'] in ('code','arc','poem','riddle','object')
        r.update(prompt=e['prompt'],target=e['target'])
    rows.append(r);types[e['kind']]+=1
assert len(assets)==179 and len(images)==347
contents=json.dumps(rows,ensure_ascii=False,separators=(',',':')).encode()
manifest=dict(rows=len(rows),source_sha256=sha(x),dataset_sha256=meta['dataset_sha256'],by_kind=dict(types),
              images=len(images),text=len(rows)-len(images),payload_sha256=sha(contents))
with ZipFile(D/'teacher_inputs.zip','x')as z:
    put(z,'rows.json',contents)
    for name,b in sorted(assets.items()):put(z,'images/'+name+'.png',b)
manifest['zip_sha256']=sha((D/'teacher_inputs.zip').read_bytes())
(D/'inputs_summary.json').write_text(json.dumps(manifest,indent=2),'utf8')
print(json.dumps(manifest))
