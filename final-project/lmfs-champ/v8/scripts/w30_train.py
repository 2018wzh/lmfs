import os,sys,inspect,json,math
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
import torch
assert torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(16*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
sys.path.insert(0,str(Path('../lmfs-v5/train').resolve()))
import train_lora as tr
tr.spec.LANGUAGE_LORA_R=32
tr.spec.LANGUAGE_LORA_ALPHA=64
data=Path('data_gen_v2/picture_exact_v2.jsonl')
rows=list(map(json.loads,data.open()))
assert all(r['kind']=='picture' and r['bank52_leakage_hits']==0 and r['prompt'].startswith('[PICTURE]\n') and r['target'].strip() for r in rows)
import hashlib
assert len(rows)==len({r['id'] for r in rows})==1369
for row in rows:
    assert hashlib.sha256((data.parent/row['image']).read_bytes()).hexdigest()==row['image_sha256']
acc=5
steps=math.ceil(len(rows)/acc)
print('rows,acc,steps',len(rows),acc,steps)
src=inspect.getsource(tr.main)
anchor='                output=ddp(**inputs,logits_to_keep=positions,use_cache=False)'
assert src.count(anchor)==src.count('assert torch.isfinite(loss);')==1
src=src.replace(anchor,"""                with torch.no_grad(), model.disable_adapter():
                    model.eval()
                    ref=model(**inputs,logits_to_keep=positions,use_cache=False).logits.float().softmax(-1)
                model.train()
"""+anchor).replace('assert torch.isfinite(loss);',"""kl=torch.nn.functional.kl_div(output.logits.float().log_softmax(-1),ref,reduction='sum')/positions.numel()
                loss=loss+0.15*kl
                if micro==0 and step%25==0:print('KL',step,kl.item())
                assert torch.isfinite(loss);""")
exec(src,tr.__dict__)
sys.argv=['w30','--model',str(Path('../lmfs-v6/candidate_v6_p305t_trace2/model').resolve()),'--data',str(data),'--out','loras/picture_v3_from_p305t','--steps',str(steps),'--grad-accum',str(acc),'--lr','6e-6','--save-steps','500','--save-total-limit','1']
tr.main()
