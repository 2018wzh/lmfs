"""Batches for a local noncommercial academic recognition study. Do not distribute images."""
from pathlib import Path
import hashlib, json, random, tarfile, io
from PIL import Image,ImageOps
from aot_sample import selected,here
from train_gate import Checks,vd,pp,D,sha

def prepare():
    gate=Checks()
    jobs=[]
    ref=[]
    source=list(selected())
    labels=list(dict.fromkeys(name for _,name,_ in source))
    rng=random.Random(62412)
    prefix=D/'contrast_aot'
    prefix.mkdir(exist_ok=True)
    hashes=[]
    def dh(im):
        v=list(im.convert('L').resize((9,8)).getdata())
        return sum((v[i]>v[i+1])<<i for i in range(72) if i%9<8)
    with tarfile.open(D/'role_prompt.tgz','w:gz',compresslevel=2) as pack:
        for index,(cls,name,f) in enumerate(source):
            fn=here/f['filename']
            digest=sha(fn)
            assert digest==f['content_details']['sha256_hash']
            if digest in gate.im or vd.pixel_hash(fn.read_bytes()) in gate.im:continue
            with Image.open(fn) as img:
                im=ImageOps.fit(img.convert('RGB'),(384,384),method=Image.Resampling.LANCZOS,centering=(0.5,0.5))
            dhash=dh(im)
            if min(((dhash^h).bit_count() for h in hashes),default=64)<=6: continue
            hashes.append(dhash)
            key=hashlib.sha256((digest+'study-v6').encode()).hexdigest()[:20]
            names=rng.sample([n for n in labels if n!=name],8)
            names.insert(rng.randrange(9),name)
            perm=list(range(1,10));rng.shuffle(perm)
            first=perm[0]
            basename='v6aot_'+key
            q='九宫格猜角色。根据已显示的图片猜角色名。已完成选格，直接回答。'
            prompt=pp.build_cast_prompt(q,names)
            buf=io.BytesIO();im.save(buf,format='PNG');raw=buf.getvalue()
            if vd.pixel_hash(raw) in gate.im:continue
            dest=prefix/(basename+'.png')
            dest.write_bytes(raw)
            test=dict(id=basename,kind='cast',prefix='[CAST]',image=dest.name,prompt=prompt,target='ABCDEFGHI'[names.index(name)],meta=dict(group_id='aot:'+name,split='train'))
            if not gate.admit(test,prefix):continue
            pack.add(dest,arcname=dest.name)
            jobs.append(dict(id=basename,file=dest.name,first=first,prompt=prompt,
                shifted=pp.build_cast_prompt(q,[names[int(i)-1] for i in '974812635'])))
            ref.append(dict(id=basename,source='10.17632/fzrj2xc9rt.2',source_sha256=digest,orig_id=f['id'],orig_file=f['filename'],
                group_id='aot:'+name,split='train',name=name,candidates=names,first=first))
        b=json.dumps(jobs,ensure_ascii=False).encode()
        info=tarfile.TarInfo('requests.json')
        info.size=len(b)
        pack.addfile(info,io.BytesIO(b))
    (prefix/'metadata.json').write_text(json.dumps(ref,ensure_ascii=False,indent=2),'utf8')
    print('admitted',len(ref),'classes',len({r['name'] for r in ref}),'package',sha(D/'role_prompt.tgz'))
if __name__=='__main__':prepare()
