"""One additional selective picture transfer. Only accepted training labels, renderer facts and MB replay."""
from pathlib import Path
from collections import Counter
import sys,zipfile,hashlib,json,random
from picture_grade import D,eval_answer,load,clean,digest
from study_pool import gate,C
ROOT=D.parents[2]
pins={'pic_p305t.jsonl':'109d58aeace420d20c328831ea5522befdc67056e6c4c6321d45184b1d946448',
      'pic_mb.jsonl':'231b2eb423b8307a45535fc53b51af1c11bc039c304ea16b3575672504784607',
      'picture_evidence.json':'35834294fcb6547abaeb4db6066543f87a466542eb62e3c76050c084c79544da',
      'picture_refs.jsonl':'d699ba64edb3052c7d14d5b3d331a75a3701e7073e63ca3a3f102e4695a5085f',
      'picture_train.zip':'ece56d0f731e098f5f0ad6935ff44fa07317896cf349db6969fbe94b725f52e1',
      'picture_teacher.jsonl':'23124fb8a8cd83df6c7a2fc0a7896957db6ef5f40c5b48fc5067827b4969455b'}
def choose():
    for f,pin in pins.items():assert digest(D/f)==pin
    ref={t['id']:t for t in load(D/'picture_refs.jsonl')}
    teacher={t['id']:t for t in load(D/'picture_teacher.jsonl')if t['arm']=='compute'}
    views=[{r['id']:r for r in load(D/f)}for f in ['pic_p305t.jsonl','pic_mb.jsonl']]
    rank=[]
    for k,r in ref.items():
        assert all(v[k]['sha']==r['sha']for v in [teacher,*views])
        label=clean(r['reference'])
        pt,mb=[eval_answer(v[k]['views']['fast'],'fast')[0]==label for v in views]
        if eval_answer(teacher[k],'compute')[0]!=label:continue
        if not(pt or mb):continue
        category='agreement'if pt and mb else 'pt_gain'if pt else 'protect_mb'
        rank.append((int(pt and mb),hashlib.sha256(('77491'+k).encode()).hexdigest(),k,category))
    keep=[(k,cat)for _,_,k,cat in sorted(rank)]
    assert Counter(v for _,v in keep)==dict(pt_gain=37,protect_mb=6,agreement=212)
    return keep,ref
def main():
    keep,ref=choose()
    ev=json.loads((D/'picture_evidence.json').read_bytes())
    z=zipfile.ZipFile(D/'picture_train.zip')
    src={t['id']:t for t in json.loads(z.read('inputs.json'))}
    g=gate()
    records=[];images={};types=Counter();admitted=[];skipped=Counter()
    valid_paths={r['meta']['image_sha256']:(r,base)for path,base in [(ROOT/'v5/train.jsonl',ROOT/'datasets/v4_raw'),(ROOT/'v5/pictures/train.jsonl',ROOT/'v5/pictures')]for r in load(path)if r['kind']=='picture'}
    for k,method in keep:
        a=ref[k];f=ev[k]
        assert a['split']=='train'and a['family']==f['family']
        raw,folder=valid_paths[a['sha']]
        assert digest(folder/raw['image'])==a['sha']
        assert (folder/raw['image']).read_bytes()==z.read(src[k]['image'])
        pair=[]
        q=src[k]['prompt']
        if f['family']in ('anagram','symbol'):detail='按图中排列从左到右、分行从上到下抄出四个字符或符号。中间加空格，保留原始顺序。'
        elif f['family']=='city_compass_puzzle':detail='读出方位字与图中线索，用空格分开，保留原文。'
        elif f['family']=='number_equation_idiom':detail='按图抄出算式和提示词，中间用空格分开。'
        elif f['family']=='xiehouyu_panel':detail='读出歇后语的前半句，只写图中线索。'
        else:detail='按上下顺序读出画面中的两个文字线索，用空格分开。'
        for i,(prefix,prompt,target)in enumerate([('[PICTURE]',q+'\n只输出最简答案。',a['reference']),('[CHECK]',detail,f['evidence'])]):
            meta=dict(raw['meta'],split='train',group_id='pic77:'+k,role=method,proof=f['method'])
            row=dict(id='pic77_'+k+'_'+str(i),kind='picture',prompt=prefix+'\n'+prompt,prefix=prefix,
                     image=raw['image'],target=target,meta=meta)
            pair.append(row)
        import copy
        candidate=copy.copy(g)
        candidate.ids=g.ids.copy();candidate.pt=g.pt.copy()
        if not all(candidate.admit(row,folder) for row in pair):
            skipped[method]+=1
            continue
        g=candidate
        for row in pair:
            row['image']=src[k]['image']
            images[row['image']]=a['sha'];records.append(row)
        admitted.append((k,method));types[f['method']]+=1
        if len(admitted)==64:break
    rng=random.Random(799)
    ctrl=load(C/'train.jsonl')
    assert digest(C/'train.jsonl')=='54de7be6938eca26dee3d1a4b18b9c19ad5ce8d098087ce604eaa2d2fb9b34e7'
    for k,n in dict(math=40,cast=18,code=18,poem=18,arc=14,riddle=12,object=8).items():
        for r in rng.sample([x for x in ctrl if x['kind']==k],n):
            assert r['meta']['split']=='train'and g.admit(r,C)
            if r.get('image'):
                images[r['image']]=digest(C/r['image']);assert images[r['image']]==r['meta']['image_sha256']
            records.append(r)
    rng.shuffle(records)
    assert len(records)==len(g.ids)==len(g.pt)==256
    blob=b''.join(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()+b'\n'for x in records)
    state=hashlib.sha256(b'train.jsonl\0'+hashlib.sha256(blob).digest())
    for name,value in sorted(images.items()):state.update(name.encode()+b'\0'+bytes.fromhex(value))
    out=D/'transfer77.jsonl'
    out.write_bytes(blob)
    m=dict(scope='Eligible training rows only. Two-teacher agreement with original labels, plus six MB retentions. V4 artwork specs and exact V5 glyphs, no teacher explanations.',rows=len(records),images=len(images),
         pictures=len(admitted),selection=Counter(x for _,x in admitted),facts=types,object_index=True,excluded_pairs=skipped,hash=digest(out),dataset=state.hexdigest(),pins=pins)
    (D/'transfer77.json').write_text(json.dumps(m,indent=2))
    print({k:v for k,v in m.items()if k!='pins'})
if __name__=='__main__':main()
