import os,sys,inspect,json,hashlib,shutil
from pathlib import Path
import torch,torch.nn.functional as F
sys.path.insert(0,str(Path('../lmfs-v5/train').resolve()))
import train_lora as tr
from PIL import Image
cast=sys.argv[1]=='cast'
assert os.environ['CUDA_VISIBLE_DEVICES']==str(int(cast)) and torch.cuda.device_count()==1
tr.spec.LANGUAGE_LORA_R=32
tr.spec.LANGUAGE_LORA_ALPHA=64
name='cast_v9_contrastive' if cast else 'riddle_cot_v9'
data=Path('w41')/(name+'.jsonl')
rows=list(map(json.loads,data.open()))
assert all(x['bank52_leakage_hits']==0 for x in rows)
args=[]
if cast:
 assert hashlib.sha256(data.read_bytes()).hexdigest()=='d5641102ee4a82ab33c50fb4cad727aed0fd725b0205bdc9dd636422aa2b0b7d'
 for key,path in [('images','data_prep/releases/v8ready/train/images'),('w20_images','data_gen_v2/w20_images')]:
  p=data.parent/key
  if not p.exists():p.symlink_to(Path(path).resolve())
 for x in rows:assert hashlib.sha256((data.parent/x['image']).read_bytes()).hexdigest()==x['image_sha256']
 init=data.parent/'init'
 if not init.exists():shutil.copytree('loras/cast_kl_siglip/checkpoint',init,ignore=shutil.ignore_patterns('training_state.pt'))
 args=['--choice-loss','--init-adapter-from',str(init)]
 from transformers import AutoModel,AutoImageProcessor
 d='../DNR/weights/uso-hoeido-base/siglip'
 sig=AutoModel.from_pretrained(d,local_files_only=True).vision_model.eval().to('cuda',torch.bfloat16)
 proc=AutoImageProcessor.from_pretrained(d,local_files_only=True)
def relation(h,H,W):
 t=F.adaptive_avg_pool2d(h.float().reshape(H,W,-1).permute(2,0,1),(3,3)).flatten(1).T
 t=F.normalize(t)
 return t@t.T
def aux(output,row,inputs,candidate):
 s=output.logits.float()[0,0,list(candidate)]
 i=ord(row['target'])-65
 neg=s[torch.arange(9,device=s.device)!=i].max()
 margin=F.relu(.35+neg-s[i])
 kl=F.kl_div(s.log_softmax(0),s.new_tensor(row['probs']),reduction='sum') if 'probs' in row else 0
 with torch.no_grad(),Image.open(data.parent/row['image']) as im:
  pix=proc(images=im.convert('RGB'),return_tensors='pt').pixel_values.to('cuda',torch.bfloat16)
  feat=sig(pixel_values=pix).last_hidden_state[0]
  side=int(len(feat)**.5)
  ref=relation(feat,side,side)
 h=output.hidden_states[-1][inputs['input_ids']==248056]
 _,H,W=inputs['image_grid_thw'][0].tolist()
 rel=F.mse_loss(relation(h,H//2,W//2),ref)
 return .2*margin+.4*kl+.3*rel
tr.aux=aux
src=inspect.getsource(tr.main)
anchor='                output=ddp(**inputs,logits_to_keep=positions,use_cache=False)'
assert src.count(anchor)==src.count('assert torch.isfinite(loss);')==1
if cast:
 src=src.replace(anchor,anchor[:-1]+',output_hidden_states=True)').replace('assert torch.isfinite(loss);','loss=loss+aux(output,row,inputs,candidate);assert torch.isfinite(loss);')
else:
 assert len(rows)>=1000
 src=src.replace(anchor,"""                with torch.no_grad(), model.disable_adapter():
                    model.eval()
                    ref=model(**inputs,logits_to_keep=positions,use_cache=False).logits.float().softmax(-1)
                model.train()
"""+anchor).replace('assert torch.isfinite(loss);','loss=loss+.15*F.kl_div(output.logits.float().log_softmax(-1),ref,reduction="sum")/positions.numel();assert torch.isfinite(loss);')
exec(src,tr.__dict__)
sys.argv=['w41','--model',str(Path('base_mb' if cast else '../lmfs-v6/candidate_v6_p305t_trace2/model').resolve()),'--data',str(data),'--out','loras/'+name,'--steps','100' if cast else '200','--grad-accum','8' if cast else str((len(rows)+199)//200),'--lr','2e-6' if cast else '5e-6','--save-steps','500']+args
tr.main()

