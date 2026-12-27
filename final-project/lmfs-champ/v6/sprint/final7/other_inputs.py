"""Target-free public inputs for the remaining five subject probes. Only exactly two visible cast tiles."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import zipfile,json,random
D=Path(__file__).resolve().parent
C=D.parent/'teaching_pair/qwen4'
def h(b):return sha256(b).hexdigest()
def main():
    data=(C/'train.jsonl').read_bytes()
    assert h(data)=='54de7be6938eca26dee3d1a4b18b9c19ad5ce8d098087ce604eaa2d2fb9b34e7'
    meta=json.loads((C/'manifest.json').read_bytes())
    assert meta['train_sha256']==h(data)and meta['gate']==dict(checked=768,rejected=0,object_index=True,evaluation_records=0)
    items=[];used=set()
    for r in map(json.loads,data.splitlines()):
        if r['kind']not in {'arc','code','riddle','poem','cast'}:continue
        assert r['meta']['split']=='train'
        uid=h(r['id'].encode())
        if uid in used:raise ValueError()
        if r['kind']=='cast':
            if len(r['meta']['visible_tiles'])!=2:continue
            im=r['meta']['image_sha256']
            assert h((C/r['image']).read_bytes())==im
        else:im=None
        record=dict(id=uid,task=r['prefix'][1:-1],prompt=r['prompt'].partition('\n')[2],im=im)
        assert record['prompt']and record['task']in ('GRID','PROGRAM','RIDDLE','CODE','CAST','POEM')
        items.append(record);used.add(uid)
    random.Random(7634).shuffle(items)
    raw=json.dumps(items,separators=(',',':'),ensure_ascii=False).encode()
    assert len(items)==len(used)==379
    with zipfile.ZipFile(D.parent/'v71/teacher_inputs.zip')as z:
        for t in items:
            if t['im']:assert h(z.read('images/'+t['im']+'.png'))==t['im']
    (D/'aux_prompts.json').write_bytes(raw)
    print(h(raw),len(raw),Counter(t['task']for t in items))
if __name__=='__main__':main()
