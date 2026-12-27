import hashlib,json,torch,concurrent.futures as cf
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
torch.set_num_threads(1)
paths=['base_mb/model.safetensors','../lmfs-v6/candidate_v6_p305t_trace2/model/model.safetensors']
m,p=[safe_open(x,'pt',device='cpu') for x in paths]
assert m.keys()==p.keys()
targets=json.load(open('base_mb_adapter/adapter_config.json'))['target_modules']
import sys
ranks = [int(x) for x in sys.argv[1:]] or [64,128]
out = {r:{} for r in ranks}
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8388608),b''): h.update(chunk)
    return h.hexdigest()
def audit(k):
    a,b=m.get_tensor(k),p.get_tensor(k)
    assert a.shape==b.shape and a.dtype==b.dtype
    if torch.equal(a.reshape(-1).view(torch.uint8),b.reshape(-1).view(torch.uint8)): return {}
    d=b.float()-a.float()
    row={'max':d.abs().max().item(),'sq':d.square().sum(dtype=torch.float64).item()}
    if not (k.startswith('model.language_model.layers.') and k.endswith('.weight') and k.split('.')[-2] in targets):
        print('other',k,row)
        return row
    u,s,v=torch.linalg.svd(d,full_matrices=False)
    for r,weights in out.items():
        t=s[:r].sqrt()
        B=(u[:,:r]*t).bfloat16().contiguous()
        A=(t[:,None]*v[:r]).bfloat16().contiguous()
        prefix='base_model.model.'+k[:-7]
        weights[prefix+'.lora_A.weight']=A
        weights[prefix+'.lora_B.weight']=B
        row[str(r)]=[(s[r:].double()**2).sum().item(),(d.double()-B.double()@A.double()).square().sum().item()]
    return row
with cf.ThreadPoolExecutor(10) as pool:
    hashes=[pool.submit(sha,x) for x in paths]
    rows={}
    for k,row in zip(m.keys(),pool.map(audit,m.keys())):
        rows[k]=row
        if len(rows)%20==0: print(len(rows),len(out[ranks[0]])//2)
    inputs=[h.result() for h in hashes]
print(inputs)
Path('reports/w10_diff.json' if not sys.argv[1:] else f'reports/delta_{ranks[0]}_diff.json').write_text(json.dumps(rows))
for r,weights in out.items():
    assert len(weights)==400,len(weights)
    dest=Path(f'loras/p305t_delta_r{r}')
    dest.mkdir()
    config=dict(peft_type='LORA',r=r,lora_alpha=r,target_modules=targets,bias='none',inference_mode=True,base_model_name_or_path=str(Path('base_mb').resolve()))
    (dest/'adapter_config.json').write_text(json.dumps(config,indent=2))
    file=dest/'adapter_model.safetensors'
    save_file(weights,str(file),metadata={'format':'pt','mb':inputs[0],'p305t':inputs[1]})
    data=[x for x in rows.values() if str(r) in x]
    print(r,[ (sum(x[str(r)][i] for x in data)/sum(x['sq'] for x in data))**.5 for i in range(2)],sum(f.stat().st_size for f in dest.iterdir()),sha(file))

