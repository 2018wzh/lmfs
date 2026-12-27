"""Check source, adapter and dataset identity, then tokenize each pool with the real base processor on CPU."""
from pathlib import Path
import os,subprocess,sys,shutil,json,hashlib,zipfile
from collections import Counter
P=Path('/data/lmfs2026/wzhgjz/final_project')
D=Path.cwd()
assert D==P/'v6_review_1224/sprint7' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
def sha(f):
    with f.open('rb') as z:return hashlib.file_digest(z,'sha256').hexdigest()
assert sha(D/'poetry_primary.zip')=='5deff1966d94c34b4b1e18331d39ca639a2b0232ce6db00f5f1b062020838d7e'
assert sha(D/'gen2_delta_b.zip')=='345b43de2ff25740a39c0676583bef62d2473e8ff607ff9acde66d0ba9d9044a'
src=P/'runs/w9_v3_incremental_lr2e5'
assert sha(src/'checkpoint-epoch-000001/adapter_model.safetensors')=='a4099b427a0c5d460c6ea0bfd8dd88a8e4152fa6d320c8006c7d39a2425e65e4'
parent=json.loads((src/'merge_ep1_s080.json').read_text())
assert parent['merged']['files']['model.safetensors']=='75488277eca1221350439ef588647e12b62850965e15fb22bf3c19f23b0fbef1'
assert parent['adapter_scale']==.8 and parent['comparison']['argmax_rate']==1.0
base=Path('/data/lmfs2026/base-models/Qwen3.5-4B-Base')
for f,h in parent['base']['files'].items():
    assert sha(base/f)==h,f
print('parent and base fingerprints OK',flush=True)
for i in ['a','b']:
    name='gen2_'+i
    dest=D/name
    if not dest.exists():
        if i=='b':
            dest.mkdir()
            shutil.copytree(D/'gen2_a/images',dest/'images')
            shutil.copyfile(D/'gen2_a/verify.py',dest/'verify.py')
        with zipfile.ZipFile(D/('poetry_primary.zip' if i=='a' else 'gen2_delta_b.zip')) as z:
            assert all((D/f).resolve().is_relative_to(dest) and not (D/f).exists() for f in z.namelist())
            z.extractall(D)
subprocess.run([sys.executable,'-B','gen2_a/verify.py','gen2_a','gen2_b'],check=True)
from transformers import AutoProcessor
sys.path.insert(0,str(D/'train4'))
from train.train_lora import load_rows,prepare
processor=AutoProcessor.from_pretrained(str(base),local_files_only=True)
summary={}
for tag in ('gen2_a','gen2_b'):
    rows,root,h=load_rows(D/tag/'train.jsonl')
    assert h==json.loads((D/tag/'manifest.json').read_text())['dataset_sha256']
    assert len(rows)==2048
    lengths=[];labelcounts=[]
    for row in rows:
        assert row['meta']['split']=='train'
        x,labels,_=prepare(row,processor,'cpu',65536,False,root)
        lengths.append(labels.numel());labelcounts.append((labels!=-100).sum().item())
        if len(lengths)%512==0:print(tag,len(lengths),max(lengths),flush=True)
    assert max(lengths)<=8192 and min(labelcounts)>0
    summary[tag]=dict(dataset=h,rows=len(rows),tokens=sum(lengths),max_length=max(lengths),labels=sum(labelcounts),kind=Counter(r['kind'] for r in rows))
(D/'poetry_ready.json').write_text(json.dumps(summary,indent=2))
print('passed',summary)
