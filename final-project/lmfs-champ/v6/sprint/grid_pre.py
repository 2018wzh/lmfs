from pathlib import Path
import os,hashlib,sys,json
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
from transformers import AutoProcessor
D=Path.cwd()
P=D.parents[1]
sys.path.insert(0,str(D/'train4'))
from train.train_lora import load_rows,prepare
assert (D/'grid_pair/manifest.sha256').exists()
pr=AutoProcessor.from_pretrained('/data/lmfs2026/base-models/Qwen3.5-4B-Base',local_files_only=True)
out={}
for arm in ('readable','matrix'):
 d=D/'grid_pair'/arm
 rows,root,h=load_rows(d/'train.jsonl')
 assert h in {'34742e9820f4def2e8c20a639bbc1c24c0736b881f6017280e54a355ed85a261','41ef641c4c4f15fde50e4676f7930f79e90807f2b5433afbdc9eee3b25fcd929'}
 assert len(rows)==768 and h==json.loads((d/'manifest.json').read_text())['dataset_sha256']
 if arm=='readable':left=rows
 else:assert all({k:v for k,v in x.items() if k!='target'}=={k:v for k,v in y.items() if k!='target'} for x,y in zip(rows,left))
 s=[]
 for r in rows:
  assert r['meta']['split']=='train'
  x,l,c=prepare(r,pr,'cpu',65536,False,root)
  s.append((int((l!=-100).sum()),l.numel(),r['kind']))
 assert min(a for a,b,k in s)>0 and max(b for a,b,k in s)<=8192
 out[arm]=dict(dataset=h,examples=len(s),supervised=sum(a for a,b,k in s),math_supervised=sum(a for a,b,k in s if k=='math'),max_length=max(b for a,b,k in s))
 print(arm,out[arm],flush=True)
Path('grid_ready.json').write_text(json.dumps(out,indent=2))
