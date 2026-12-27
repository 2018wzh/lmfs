"""Re-extract two complementary targets on paired, approved image examples.
Vision sees only the original image. The language tower consumes the training-only
transcription, prompt and teacher-forced output, separately per response format.
It does not claim an image-conditioned language hidden state in QEngine.
"""
from pathlib import Path
from hashlib import sha256
import json,zipfile,os
D=Path(__file__).resolve().parent
Z=D/'h75';V=D.parent/'v71'
h=lambda b:sha256(b).hexdigest()
def original(name,pin):
    b=(V/name).read_bytes();assert h(b)==pin
    return b.decode()
def make():
    assert __debug__
    Z.mkdir(exist_ok=True)
    assert h((D/'lessons.zip').read_bytes())=='cf39c37be498146400217fdb659ed5015b891e6648ca745181b3b0156a9376f7'
    with zipfile.ZipFile(D/'lessons.zip')as book:
        def rows(arm):return [t for t in map(json.loads,book.read(arm+'.jsonl').splitlines())if t['meta']['source']=='v7_generated']
        a,b=rows('reader'),rows('script')
        assert len(a)==len(b)==250
    facts={t['id']:t for t in map(json.loads,(D/'grids/truth.jsonl').read_bytes().splitlines())}
    dataset=[]
    images={}
    for x,y in zip(a,b):
        assert x['id']==y['id']and x['image']==y['image']and x['meta']==y['meta']
        assert x['meta']['split']=='train'and x['meta']['teacher_checked']and not x['meta'].get('diagnostic_only')
        assert facts[x['id']]['cells']==json.loads(x['target'])
        blob=(D/'grids'/x['image']).read_bytes()
        sig=h(blob);assert sig==x['meta']['image_sha256']
        images['images/'+sig+'.png']=blob
        dataset.append(dict(key=h(x['id'].encode()),image=sig,reader=[x['prompt'],x['target']],script=[y['prompt'],y['target']]))
    assert len(images)==250
    raw=json.dumps(dataset,ensure_ascii=False,separators=(',',':')).encode()
    import io
    temp=io.BytesIO()
    with zipfile.ZipFile(temp,'w')as z:
        for name,data in [('rows.json',raw),*images.items()]:
            e=zipfile.ZipInfo(name,(2026,12,25,0,0,0));e.external_attr=0o100600<<16
            z.writestr(e,data,compress_type=zipfile.ZIP_DEFLATED)
    dest=Z/'teacher_inputs.zip'
    if dest.exists():assert dest.read_bytes()==temp.getvalue()
    else:dest.write_bytes(temp.getvalue())
    assert not (Z/'features.npz').exists()
    pin=h(dest.read_bytes())
    s=original('qengine_export.py','1342debee2da8555327e0d402ea3fb6adc1fcc6b3661f38eefbfd6eafded6d4a')
    s=s[:s.index("PIN='")]+"PIN='"+pin+"'\nROWS='"+h(raw)+"'\n"+s[s.index('def sha('):]
    s=s[:s.index('def read_data():')]+'''def read_data():
    src=DATA/'teacher_inputs.zip'
    assert digest(src)==PIN
    texts=[];images=[]
    with zipfile.ZipFile(src)as z:
        blob=z.read('rows.json')
        assert sha(blob)==ROWS and z.testzip()is None and len(z.namelist())==251
        rows=json.loads(blob);assert len(rows)==len({r['key']for r in rows})==250
        tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
        for r in rows:
            assert set(r)=={'key','image','reader','script'}
            b=z.read('images/'+r['image']+'.png')
            assert sha(b)==r['image']
            with Image.open(io.BytesIO(b))as im:im.verify()
            images.append((r['key'],b))
        for arm in ('reader','script'):
            for r in rows:
                prompt,target=r[arm]
                prefix=tok.encode('Verified grid (rows top to bottom): '+r['reader'][1]+'\\n'+prompt,add_special_tokens=False).ids
                answer=tok.encode(target,add_special_tokens=False).ids
                ids=prefix+answer
                assert prefix and answer and len(ids)<4096 and 0<=min(ids)<=max(ids)<248320
                texts.append((r['key'],ids,len(prefix)))
    print('new approved images',len(images),'target spans',len(texts),'max tokens',max(len(t[1]) for t in texts),flush=True)
    return images,texts
'''+s[s.index('def upper('):]
    s=s.replace("write('language',upper(sim(reps)),","write('language',np.stack([upper(sim(reps[:,:250])),upper(sim(reps[:,250:]))]),")
    s=s.replace("scope='mean over teacher-forced target without EOS'","scope='text plus verified grid, mean over target, no EOS',arms=['reader','script']")
    s=s.replace("('language',(2,88410)),('visual',(347,2,120))","('language',(2,2,31125)),('visual',(250,2,120))")
    s=s.replace('V7.1 offline-only','V7.5 training-only')
    compile(s,'qengine_export.py','exec')
    (Z/'qengine_export.py').write_bytes(s.encode())
    c=original('capture.sh','f7f8b260470c4058908761c7732626c3213f8f0ddbf6efbffa829b0cf7b2c9b7')
    c=c.replace('/tmp/lmfs-v6-zhw-1224/v71','/tmp/lmfs-v6-zhw-1224/final7/h75').replace('lmfs-v71-','lmfs-v75-').replace('lmfs.v71','lmfs.v75')
    c=c.replace('--mount type=bind,src=/tmp/lmfs-v6-zhw-1224/diagrams,dst=/math,readonly ','')
    c=c.replace('exec 7>../teacher.lock','exec 7>../../teacher.lock')
    c=c.replace('test ! -e stop','test ! -e stop; test ! -e ../stop')
    c=c.replace('test ! -e "$control";',"""test "$(date +%s)" -lt "$(date -d '2026-12-25 10:30' +%s)"
test "$(cat ../aux.exit)" = 0;test ! -e ../stop
test ! -e "$control";""")
    c=c.replace('profile=()\nrun check',"""profile=()
echo '"""+h(s.encode())+"""  qengine_export.py
"""+pin+"""  teacher_inputs.zip'|sha256sum -c -
run check""")
    (Z/'capture.sh').write_bytes(c.encode())
    v=original('verify_service.sh','3504654d9fd7f9a4d401d0ce6e5af5654fa2d8c37f1c26657ac4198238a03ac6')
    (Z/'verify_service.sh').write_bytes(v.replace('../teacher.lock','../../teacher.lock').encode())
    manifest={name:h((Z/name).read_bytes())for name in ('capture.sh','qengine_export.py','verify_service.sh','teacher_inputs.zip')}
    manifest['input_order']=h(raw)
    (Z/'stage.json').write_text(json.dumps(manifest,indent=2))
    print(manifest)
if __name__=='__main__':make()
