"""Small DPO vs SFT ablation. Teacher preferences are never used as correctness labels."""
from pathlib import Path
import json,os,random,hashlib,statistics,time,sys
from collections import Counter
import torch
from torch.nn import functional as F
from peft import PeftModel
from transformers import AutoProcessor
from train.train_lora import load_base
from online import prepare_prompt,forward

ROOT=Path('/sata/public/zhw/lmfs-v6')
V=ROOT.parent/'lmfs-v5'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(tag):
    assert tag in ('pair_sft','pair_dpo')
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu in ('0','1') and torch.cuda.device_count()==1 and 'L40' in torch.cuda.get_device_name(0)
    out=ROOT/tag
    assert out.is_dir() and not (out/'learned').exists()
    data=ROOT/'pools/preference/pairs.jsonl'
    assert digest(data)=='d7bd14e86b54399e710a9c371a7a598ef9080aa1928dea0d30234ae78b327f1a'
    rows=list(map(json.loads,data.open()))
    assert len(rows)==192 and Counter(r['kind'] for r in rows)==dict(arc=96,math=96)
    for r in rows:
        assert r['meta']['split']=='train' and r['target']!=r['rejected']
        if r['image']:
            img=data.parent/r['image']
            assert img.resolve().parent==data.parent and digest(img)==r['meta']['image_sha256']
            r['image']=str(img)
    base=V/'pilot/merged'
    init=ROOT/'p2/model_run/checkpoint-epoch-000001'
    assert digest(init/'adapter_model.safetensors')=='87878ba3bcede82138d25c8443fde8e48e318e8016ca993e32608efc222f5bf5'
    proc=AutoProcessor.from_pretrained(base,local_files_only=True)
    torch.manual_seed(60701)
    m=PeftModel.from_pretrained(load_base(str(base),'cuda'),init,is_trainable=True)
    m.eval()
    count=0
    for module in m.modules():
        if 'default' in getattr(module,'scaling',{}) if isinstance(getattr(module,'scaling',None),dict) else False:
            module.scaling['default']*=.8;count+=1
    params=[p for _,p in m.named_parameters() if p.requires_grad]
    assert len(params)==400 and count==200
    opt=torch.optim.AdamW(params,lr=2e-6,weight_decay=0)
    def encode(y):
        return torch.tensor(proc.tokenizer.encode(y,add_special_tokens=False)+[proc.tokenizer.eos_token_id],device='cuda')
    def scores(x,row):
        return forward(m,x,encode(row['target'])),forward(m,x,encode(row['rejected']))
    reference={}
    if tag=='pair_dpo':
        with torch.no_grad():
            for i,r in enumerate(rows):
                x=prepare_prompt(proc,r)
                pos,neg=scores(x,r)
                assert torch.isfinite(pos).all() and torch.isfinite(neg).all()
                reference[r['id']]=float(pos.sum()-neg.sum())
                if i%16==15:print('frozen_reference',i+1,len(rows),flush=True)
        assert len(reference)==len(rows)
    t0=time.monotonic()
    hist=[]
    opt.zero_grad(set_to_none=True)
    for i,r in enumerate(rows,1):
        x=prepare_prompt(proc,r)
        if tag=='pair_dpo':
            pos,neg=scores(x,r)
            delta=pos.sum()-neg.sum()-reference[r['id']]
            if i<=4:assert abs(float(delta.detach()))<.05
            # Keep the same supervised loss and add a bounded preference term.
            loss=-pos.mean()-.25*F.logsigmoid(.10*delta)
        else:
            pos=forward(m,x,encode(r['target']))
            loss=-pos.mean()
        assert torch.isfinite(loss)
        (loss/4).backward()
        if i%4==0:
            grad=float(torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True))
            opt.step();opt.zero_grad(set_to_none=True)
            stat=dict(step=i//4,loss=float(loss.detach()),grad_norm=grad,elapsed=time.monotonic()-t0)
            print(json.dumps(stat),flush=True)
            hist.append(stat)
    m.save_pretrained(out/'learned',selected_adapters=['default'])
    result=dict(mode=tag,train_only=True,total=len(rows),step=len(hist),lr=2e-6,source=digest(data),
        checkpoint=digest(out/'learned/adapter_model.safetensors'),parent=digest(init/'adapter_model.safetensors'),
        using_fixed_reference=(len(reference)==192),steps=hist)
    (out/'report.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run(sys.argv[1])
