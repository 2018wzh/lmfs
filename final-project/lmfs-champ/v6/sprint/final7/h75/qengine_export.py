"""V7.5 training-only QEngine feature exporter. Stops at public training targets.
No HTTP listener, no intervention in a running engine, no free decoding.
"""
from pathlib import Path
import hashlib,os,sys,json,gzip,time,io,zipfile,collections,ctypes
from unittest.mock import patch
import numpy as np
from PIL import Image
from tokenizers import Tokenizer
APP=Path('/app');DATA=Path('/job');MODEL=Path('/teacher')
sys.path.insert(0,str(APP/'server'))
LIB=APP/'build/libqflash_q35.so'
PIN='f40122aefafd9d63fddcfd782217dcbf3df83a5716b4f52e6fec23ae5d984076'
ROWS='ec508de0584e968144d5f8fc508cfb81967ea182eabe15304bbfbf37a2fab8ac'
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(f):
    with f.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def check():
    assert __debug__ and (APP/'VERSION').read_text().strip().lstrip('v').startswith('1.7.4')
    names={LIB:'619cde9123454fc695869d1c65f61a183b1718e8ce934477ecda110bc30bffda',
        APP/'server/vision.py':'200dee34e5710d537ed2a3180f98fa6e301ccfad6f532faddc5f7c69528634cc',
        APP/'server/engine.py':'13862c13e9e64600573c8b3ab12a1892506713a62422e7a0fbb0fe841e568fd4',
        APP/'server/steering.py':'5263e5ad94844da4461ed40db22b0f760005b6fbeea21030dd00090b8b1f8116',
        MODEL/'config.json':'f837ec8ac1a5b5d09e485027c6a5f4f075d547d62e87360f5b9e717a6cbf6711',
        MODEL/'tokenizer.json':'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e'}
    assert all(digest(f)==h for f,h in names.items())
    c=json.loads((MODEL/'config.json').read_bytes());t=c['text_config'];v=c['vision_config']
    assert c['model_type']=='qwen4_moe' and (t['num_hidden_layers'],t['hidden_size'],t['vocab_size'])==(40,2048,248320)
    assert (v['depth'],v['hidden_size'],v['spatial_merge_size'])==(27,1152,2)
    return {str(f):h for f,h in names.items()}
def read_data():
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
                prefix=tok.encode('Verified grid (rows top to bottom): '+r['reader'][1]+'\n'+prompt,add_special_tokens=False).ids
                answer=tok.encode(target,add_special_tokens=False).ids
                ids=prefix+answer
                assert prefix and answer and len(ids)<4096 and 0<=min(ids)<=max(ids)<248320
                texts.append((r['key'],ids,len(prefix)))
    print('new approved images',len(images),'target spans',len(texts),'max tokens',max(len(t[1]) for t in texts),flush=True)
    return images,texts
def upper(x):
    n=x.shape[-1]
    i,j=np.triu_indices(n,1)
    return x[...,i,j].astype('float16')
def sim(x):
    x=x.astype('float32')
    x=x-x.mean(axis=-2,keepdims=True)
    lengths=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.isfinite(x).all() and lengths.min()>1e-6
    unit=x/lengths
    gram=unit@unit.swapaxes(-2,-1)
    assert np.isfinite(gram).all() and abs(gram).max()<1.001
    return gram
def write(name,t,info):
    assert np.isfinite(t).all() and t.std()>.001
    dest=DATA/(name+'.npy')
    with dest.open('xb')as f:np.save(f,t,allow_pickle=False)
    meta=dict(payload_sha256=ROWS,source=PIN,sha256=digest(dest),shape=t.shape,dtype=str(t.dtype),sd=float(t.std()),**info)
    with (DATA/(name+'.json')).open('x')as f:json.dump(meta,f,indent=2)
    print('export_complete',name,t.shape,meta['sha256'],flush=True)

def vision(images):
    import torch
    import torch.nn.functional as F
    from vision import VisionEncoder
    assert torch.cuda.device_count()==2
    v=VisionEncoder(str(MODEL),device='cuda:0')
    out=[];stamp=hashlib.sha256()
    @torch.no_grad()
    def capture(im):
        p,g=v.preprocess(im);_,gh,gw=g
        assert gh%2==gw%2==0 and min(gh,gw)>=8
        states=[]; calls=0
        saved=F.layer_norm
        def tap(x,*args,**kw):
            nonlocal calls
            # Input to block 14 norm1, then input to merger norm: residuals after 13 and 27 blocks.
            if calls in (26,54):
                assert x.shape==(gh*gw,1152)
                # QEngine orders each 2x2 patch group together, in raster order by merged token.
                h=x.detach().float().reshape(gh//2,gw//2,4,-1).mean(dim=2).permute(2,0,1)
                cells=F.adaptive_avg_pool2d(h,(4,4)).flatten(1).T.contiguous().cpu().numpy()
                states.append(cells)
            calls+=1
            return saved(x,*args,**kw)
        with patch.object(F,'layer_norm',tap):
            result=v.encode(p,g)
        assert len(states)==2 and calls==55 and torch.isfinite(result).all()
        return np.stack(states),result
    for i,(key,raw)in enumerate(images):
        with Image.open(io.BytesIO(raw))as im:
            h,z=capture(im)
            if i==0:
                untouched=v.encode(*v.preprocess(im))
                assert torch.equal(z.cpu(),untouched.cpu())
                assert not np.allclose(h[0],h[1])
                print('vision capture transparent',flush=True)
        stamp.update(h.tobytes());out.append(upper(sim(h)))
        if (i+1)%50==0:print('vision',i+1,flush=True)
    write('visual',np.stack(out),dict(tower='Qwen4-ViT',blocks=[13,27],patch_grid=4,
        input_channels=1152,residual_stream_sha256=stamp.hexdigest(),unchanged_forward=True))
def language(texts):
    from engine import Engine
    eng=Engine(str(MODEL),devices='0,1',max_t=8192,split='',lib_path=str(LIB),vocab=248320)
    parts=[];stamp=hashlib.sha256()
    try:
        assert eng.has('qe_capture')
        print('engine ready',eng.max_t,eng.par['mode'],flush=True)
        def cap(ids,lo):
            x=np.ctypeslib.as_array(eng.capture(ids,lo,40,2048)).reshape(40,2048).copy()
            assert np.isfinite(x).all() and np.linalg.norm(x,axis=1).min()>1e-5
            return x
        for i,(key,ids,lo)in enumerate(texts):
            h=cap(ids,lo)
            if i==0:
                again=cap(ids,lo)
                assert np.allclose(h,again,rtol=.02,atol=.01)
                assert not np.allclose(h,cap(ids,0))
                assert not np.allclose(h[19],h[35])
                print('capture verified, position-sensitive, all 40 layers live',flush=True)
            parts.append(h[[19,35]]);stamp.update(h.tobytes())
            if (i+1)%40==0:print('text',i+1,flush=True)
    finally:eng.close()
    reps=np.stack(parts,axis=1)
    write('language',np.stack([upper(sim(reps[:,:250])),upper(sim(reps[:,250:]))]),dict(network='Qwen4-35B-A3B-KF4',blocks=[20,36],
        input_channels=2048,scope='text plus verified grid, mean over target, no EOS',arms=['reader','script'],residual_stream_sha256=stamp.hexdigest()))
def finish(hashes):
    arrays={}
    meta=dict(teacher='Qwen4-35B-A3B KF4',engine='QEngine 1.7.4',pins=hashes,source=PIN,inputs=ROWS)
    for tag,shape in [('language',(2,2,31125)),('visual',(250,2,120))]:
        f=DATA/(tag+'.npy');m=json.loads((DATA/(tag+'.json')).read_bytes())
        arr=np.load(f,allow_pickle=False)
        assert digest(f)==m['sha256'] and arr.shape==shape and m['payload_sha256']==ROWS
        arrays[tag]=arr
        meta[tag]=m
    dest=DATA/'features.npz'
    with dest.open('xb')as fp:np.savez_compressed(fp,**arrays)
    meta['npz_sha256']=digest(dest)
    with (DATA/'features.json').open('x')as fp:json.dump(meta,fp,indent=2)
    print('DONE',meta['npz_sha256'],flush=True)
if __name__=='__main__':
    hashes=check();images,texts=read_data();mode=sys.argv[1]
    if mode=='vision':vision(images)
    elif mode=='language':language(texts)
    elif mode=='pack':finish(hashes)
    elif mode=='check':print('input checks passed',flush=True)
    else:raise ValueError(mode)
