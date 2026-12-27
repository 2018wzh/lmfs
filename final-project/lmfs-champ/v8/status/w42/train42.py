import os,sys,inspect,json,hashlib
from pathlib import Path
import torch,torch.nn.functional as F
sys.path.insert(0,str(Path('../lmfs-v5/train').resolve()))
import train_lora as tr
assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(14*1024**3/torch.cuda.get_device_properties(0).total_memory)
tr.spec.LANGUAGE_LORA_R=16
tr.spec.LANGUAGE_LORA_ALPHA=32
name='math_mopd_v9'
data=Path('w42')/(name+'.jsonl')
assert hashlib.sha256(data.read_bytes()).hexdigest()==sys.argv[1]
rows=list(map(json.loads,data.open()))
assert 800<=len(rows)<=1200 and 2*sum(x['replay'] for x in rows)==len(rows)
assert all(x['bank52_leakage_hits']==0 and x['top'] for x in rows)
def soft(logits,row):
 p,ids,v=zip(*row['top'])
 device=logits.device
 def pad(a,x):return [b+[x]*(5-len(b)) for b in a]
 ix=torch.tensor(p,device=device)
 probs=torch.tensor(pad(v,-1e9),device=device).softmax(-1)
 scores=logits[0][ix[:,None],torch.tensor(pad(ids,0),device=device)].float()
 scores=scores.masked_fill(probs==0,-1e9)
 return F.kl_div(scores.log_softmax(-1),probs,reduction='batchmean')
tr.soft=soft
src=inspect.getsource(tr.main)
anchor='                output=ddp(**inputs,logits_to_keep=positions,use_cache=False)'
assert src.count(anchor)==src.count('assert torch.isfinite(loss);')==1
src=src.replace(anchor,"""                with torch.no_grad(),model.disable_adapter():
                    model.eval()
                    ref=model(**inputs,logits_to_keep=positions,use_cache=False).logits.float().softmax(-1)
                model.train()
"""+anchor).replace('assert torch.isfinite(loss);','loss=loss+.5*soft(output.logits,row)+.3*F.kl_div(output.logits.float().log_softmax(-1),ref,reduction="sum")/positions.numel();del ref;assert torch.isfinite(loss);')
exec(src,tr.__dict__)
acc=5 if len(rows)<=950 else 6
sys.argv=['w42','--model',str(Path('base_mb').resolve()),'--data',str(data),'--out','loras/'+name,'--steps',str((len(rows)+acc-1)//acc),'--grad-accum',str(acc),'--lr','3e-6','--save-steps','500']
tr.main()
