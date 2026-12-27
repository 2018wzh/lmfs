#!/usr/bin/env bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v8
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/sata/public/zhw/lmfs-v5/deps
exec 9>status/merge.lock
flock -n 9
a=base_mb_adapter
z=$a/mb_adapter_bf16.safetensors.zst
test "$(stat -c %s "$z")" = 379980414
test -z "$(ls -A base_mb)"
for f in adapter_config.json chat_template.jinja processor_config.json tokenizer_config.json tokenizer.json; do test -s "$a/$f"; done
zstd -dc "$z" > "$a/adapter_model.safetensors.tmp"
mv "$a/adapter_model.safetensors.tmp" "$a/adapter_model.safetensors"
../lmfs-champ-v3/.venv-vllm/bin/python -B - <<'PY'
import torch,json,tempfile,shutil,gc
from pathlib import Path
from transformers import Qwen3_5ForConditionalGeneration as Model,AutoTokenizer
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from safetensors import safe_open
torch.set_num_threads(8)
a=Path('base_mb_adapter')
with safe_open(str(a/'adapter_model.safetensors'),framework='pt') as f:
 assert len(f.keys())==400 and all(f.get_slice(k).get_dtype()=='BF16' for k in f.keys())
def load(p):return Model.from_pretrained(p,dtype=torch.bfloat16,local_files_only=True).eval()
m=PeftModel.from_pretrained(load('../lmfs-v5/base'),str(a),autocast_adapter_dtype=False).eval()
layers=[x for x in m.modules() if isinstance(x,LoraLayer)]
assert len(layers)==200
for x in layers:
 x.set_scale('default',0.8)
 assert abs(x.scaling['default']-0.8*x.lora_alpha['default']/x.r['default'])<1e-6
del layers,x
tok=AutoTokenizer.from_pretrained(a)
@torch.inference_mode()
def probe(model):
 return [int(model(input_ids=tok(s,return_tensors='pt').input_ids,use_cache=False).logits[0,-1].argmax()) for s in ('The capital of France is','1 + 1 =','中国的首都是')]
def clean(model):
 assert not any(isinstance(x,LoraLayer) for x in model.modules())
 assert not any('lora_' in k for k in model.state_dict())
 assert all(x.dtype==torch.bfloat16 for x in model.parameters())
before=probe(m)
merged=m.merge_and_unload(safe_merge=True).eval()
clean(merged)
assert probe(merged)==before
out=Path(tempfile.mkdtemp(prefix='merge-',dir='runs'))
merged.save_pretrained(out)
for f in ['chat_template.jinja','processor_config.json','tokenizer_config.json','tokenizer.json']:shutil.copy2(a/f,out/f)
del m,merged
gc.collect()
saved=load(out)
clean(saved)
assert probe(saved)==before
Path('base_mb').rmdir()
out.rename('base_mb')
Path('status/merge.json').write_text(json.dumps(dict(scale=.8,dtype='bf16',residual=0,argmax=before)))
print('PASS',before)
PY
