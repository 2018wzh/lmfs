"""Exact concatenation of low rank factors for a static model. CPU only; keeps originals intact."""
from pathlib import Path
import hashlib,json,sys,math

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def config(a,b):
    keys=('rank_pattern','alpha_pattern','r','lora_alpha','bias','base_model_name_or_path')
    assert isinstance(a['target_modules'],list) and isinstance(b['target_modules'],list)
    assert sorted(a['target_modules'])==sorted(b['target_modules'])
    assert all(a[k]==b[k] for k in keys)
    assert all(x['bias']=='none' and not x['use_rslora'] and not x['use_dora'] for x in [a,b])
    assert a['r']==128 and a['lora_alpha']==256 and len(a['rank_pattern'])==200
    assert set(a['rank_pattern'].values())=={128} and set(a['alpha_pattern'].values())=={256}
    out=dict(a)
    for key in ('r','lora_alpha'):out[key]*=2
    for key in ('rank_pattern','alpha_pattern'):out[key]={k:v*2 for k,v in a[key].items()}
    return out

def combine(lhs,rhs,output,ratio,leftsha,rightsha):
    import torch
    from safetensors.torch import safe_open,save_file
    torch.set_num_threads(2)
    rng=torch.Generator(device='cpu').manual_seed(62460)
    left=lhs/'adapter_model.safetensors'
    right=rhs/'adapter_model.safetensors'
    assert math.isfinite(ratio) and 0<ratio<1
    assert not output.exists() and digest(left)==leftsha and digest(right)==rightsha
    master=config(*[json.loads((t/'adapter_config.json').read_text()) for t in [lhs,rhs]])
    transformed={}
    diffs=[]
    with safe_open(str(left),framework='pt',device='cpu') as lf, safe_open(str(right),framework='pt',device='cpu') as rt:
        assert set(lf.keys())==set(rt.keys()) and len(lf.keys())==400
        for name in sorted(lf.keys()):
            if not name.endswith('.lora_A.weight'):continue
            bn=name.replace('.lora_A.weight','.lora_B.weight')
            a,b,c,d=lf.get_tensor(name),lf.get_tensor(bn),rt.get_tensor(name),rt.get_tensor(bn)
            assert a.shape==c.shape and b.shape==d.shape and a.shape[0]==b.shape[1]==128
            assert all(m.dtype==torch.float32 and torch.isfinite(m).all() for m in [a,b,c,d])
            A=torch.cat([a,c],0)
            B=torch.cat([b*(1-ratio),d*ratio],1)
            x=torch.randn((2,a.shape[1]),generator=rng)
            expected=((x@a.T)@b.T)*(1-ratio)+((x@c.T)@d.T)*ratio
            actual=(x@A.T)@B.T
            torch.testing.assert_close(expected,actual,rtol=2e-4,atol=2e-5)
            diffs.append(float((actual-expected).abs().max()))
            transformed[name]=A.contiguous()
            transformed[bn]=B.contiguous()
    assert len(diffs)==200
    output.mkdir()
    save_file(transformed,output/'adapter_model.safetensors',metadata={'format':'pt'})
    (output/'adapter_config.json').write_text(json.dumps(master,indent=2))
    report=dict(lhs=str(lhs),rhs=str(rhs),alpha_right=ratio,hashes=[leftsha,rightsha],
                combined=digest(output/'adapter_model.safetensors'),modules=len(diffs),max_difference=max(diffs))
    (output.parent/(output.name+'_combine.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    combine(*(Path(x).resolve() for x in sys.argv[1:4]),float(sys.argv[4]),*sys.argv[5:7])
