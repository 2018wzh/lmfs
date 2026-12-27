"""Optional half-step in adapter parameter space along the verified MB -> picture continuation."""
from pathlib import Path
import hashlib,json,os,shutil,sys,math
D=Path(__file__).resolve().parent.parent
def sha(f):
    with f.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def folder(name):return D/name/'checkpoints/checkpoint-epoch-000001'
PINS={'mb':('1adae0d866e43af160e726a5bc555c31ed3c29ccb1ee54e624bf6c4681967d17','900fa3e4fbf3a621d760259768f0561c1c02b19fa7e92fea29b8efd80dd31ffe'),
      'z7pt':('77be379428a60ba7d74a7b7879ad3d7cb0e030adad3b126bd64aea4fcc9a61fd','3fd8360215f6b12e56e80dfb86ba3221a7ab755653886fc0538f84c9a482ff90')}
def inputs():
    cfgs=[]
    for name,(cfg,pin)in PINS.items():
        f=folder(name)
        assert sha(f/'adapter_config.json')==cfg and sha(f/'adapter_model.safetensors')==pin
        a=json.loads((f/'adapter_config.json').read_bytes())
        assert a['r']==128 and a['base_model_name_or_path']=='/data/lmfs2026/base-models/Qwen3.5-4B-Base'
        a['target_modules']=sorted(a['target_modules'])
        cfgs.append(a)
    assert cfgs[0]==cfgs[1]
    r=json.loads((D/'z7pt/checkpoints/report.json').read_bytes())
    assert Path(r['init_adapter_from']).resolve()==folder('mb').resolve()
    assert r['dataset_hash']=='441dc61f3f30b5e7ee3d5339a587bc19d1f0a5e97cfc5c86a2c2b33c26ad0996'
    assert r['step']==32
def mix():
    import torch
    from safetensors.torch import load_file,save_file
    inputs()
    a,b=[load_file(str(folder(x)/'adapter_model.safetensors'),device='cpu') for x in ('mb','z7pt')]
    assert a.keys()==b.keys()and len(a)==400
    result={};diff=total=0.
    for k,v in a.items():
        assert v.shape==b[k].shape and v.dtype==b[k].dtype==torch.float32
        assert ('.lora_A.'in k or '.lora_B.'in k)and v.isfinite().all()and b[k].isfinite().all()
        result[k]=(v+b[k])*.5
        diff+=float((v-b[k]).square().sum());total+=float(v.square().sum())
    ratio=math.sqrt(diff/total)
    assert 0<ratio<.10,ratio
    target=D/'z7mid/adapter';target.mkdir()
    save_file(result,str(target/'adapter_model.safetensors'),metadata={'format':'pt'})
    shutil.copyfile(folder('mb')/'adapter_config.json',target/'adapter_config.json')
    readback=load_file(str(target/'adapter_model.safetensors'),device='cpu')
    assert readback.keys()==result.keys()and all(torch.equal(t,readback[k])for k,t in result.items())
    stats=dict(space='LoRA A/B coordinates, not interpolated dense weights',coefficient=.5,
               source=PINS,relative_parameter_distance=ratio,sha=sha(target/'adapter_model.safetensors'))
    (target.parent/'blend.json').write_text(json.dumps(stats,indent=2))
    print('coordinates',ratio,stats['sha'])
def verify():
    root=D/'z7mid'
    merged=json.loads((root/'merge.json').read_bytes())
    assert merged['comparison']['argmax_rate']==1 and not merged['residual_lora'] and merged['adapter_scale']==.8
    assert merged['base']['files']==json.loads((D/'mb/merge.json').read_bytes())['base']['files']
    weight=merged['merged']['files']['model.safetensors']
    assert weight==sha(root/'model/model.safetensors')
    assert all(weight!=json.loads((D/k/'approved.json').read_bytes())['weight']for k in PINS)
    with (root/'approved.json').open('x')as fp:json.dump(dict(weight=weight,argmax_rate=1.,clean=True),fp)
    print('archive',weight)
if __name__=='__main__':
    assert __debug__ and D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')
    {'preflight':inputs,'mix':mix,'verify':verify}[sys.argv[1]]()
