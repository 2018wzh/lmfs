"""Compare matched pilot trajectories. This is teacher-forced diagnostics only."""
import json,os,sys,math,statistics
from pathlib import Path
from collections import defaultdict
import torch
from transformers import AutoProcessor
from peft import PeftModel
from train.train_lora import load_base,prepare
from mopd import loss
assert os.environ['CUDA_VISIBLE_DEVICES']=='1' and 'L40' in torch.cuda.get_device_name(0)
device=torch.device('cuda')
p=Path('pilot')
tokenizer=AutoProcessor.from_pretrained(p/'merged',local_files_only=True)
base=load_base(p/'merged',device)
model=PeftModel.from_pretrained(base,p/'math/checkpoint-epoch-000001',adapter_name='math')
for k in ['arc','control']:
    model.load_adapter(p/k/'checkpoint-epoch-000001',adapter_name=k)
rows=[json.loads(l) for l in open('data/dev.jsonl')]
out={}
@torch.no_grad()
def score(r):
    inputs,y,_=prepare(r,tokenizer,device,8192,False,Path('data'))
    pos=(y[:,1:]!=-100).any(0).nonzero().flatten()
    gold=y[:,pos+1]
    assert pos.numel()>0
    logits=model(**inputs,logits_to_keep=pos,use_cache=False).logits[0].float()
    lp=logits.gather(1,gold[0,:,None]).flatten()-logits.logsumexp(-1)
    assert torch.isfinite(lp).all()
    return lp
def evaluate(k):
    model.eval()
    values=defaultdict(list)
    for i,r in enumerate(rows):
        if k in ('math','arc') and r['kind']!=k:continue
        scores=score(r)
        if i<32 and k=='shared':
            repeat=score(r)
            torch.testing.assert_close(scores,repeat,atol=1e-4,rtol=1e-4)
            assert loss(scores,scores,repeat).abs()<1e-3
        values[r['prefix']].append(round(-scores.mean().item(),6))
    out[k]={t:dict(n=len(v),nll=statistics.mean(v)) for t,v in values.items()}
    print(k,out[k],flush=True)
with model.disable_adapter():
    evaluate('shared')
for k in ['math','arc','control']:
    model.set_adapter(k)
    evaluate(k)
(p/'diagnostic.json').write_text(json.dumps(out,indent=2))
