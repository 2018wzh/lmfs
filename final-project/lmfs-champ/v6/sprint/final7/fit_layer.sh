#!/bin/bash
set -euo pipefail
umask 077
P=/data/lmfs2026/wzhgjz/final_project
D=$P/v6_review_1224/sprint7
cd "$D"
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
case "$1" in z7upper|z7lower|z7attn) lr=1.2e-5;; *) exit 43;; esac
export job="$1"
test ! -e "$job";test ! -e stop;test ! -e final7/stop;test ! -e final7/native/stop
test "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)"
test "$(df -B1 --output=avail .|tail -1)" -gt 55834574848
echo '87edc3549e752934c5ed764290131c1668f79fc286d4ce73ed7221eb7808033a  final7/prepare82b.py
f2b387fcc28ac3cb38271263b3be637aa097716aacf52a71fffef60183e758d5  final7/preserve.py
929fe73c14319dd39a21f13b0d31979ce5b37b979adca1fd3c688f377ded47bb  final7/layer_control.py
08ce729644ae14be59074ed433254076e9abe3729a12cdc5a750fac2b634d5ee  final7/train_layer.py
900fa3e4fbf3a621d760259768f0561c1c02b19fa7e92fea29b8efd80dd31ffe  mb/checkpoints/checkpoint-epoch-000001/adapter_model.safetensors
023de4e28e51ce21be6fa30ad3350f1e2e2b41533698a4c2c52898e2fd30e16d  train4/train/merge_lora.py'|sha256sum -c -
test "$(cat final7/native/datab.exit)" = 0
../env/bin/python -B final7/prepare82b.py stage
exec 8>../slot-4.lock;flock -n 8
for i in 1 2;do ../env/bin/python -B -c 'import worker_fix04 as w;assert w.idle(4)';sleep 3;done
export CUDA_VISIBLE_DEVICES=4 PYTHONPATH="$D/train4"
train="$P/.venv-train-fla/bin/python"
mkdir "$job"
phase=fit
trap 'rc=$?;echo "$phase $rc $(date -Is)" >"$D/$job/exit"' EXIT
echo "start $(date -Is)"
"$train" -B -u final7/train_layer.py --model /data/lmfs2026/base-models/Qwen3.5-4B-Base --init-adapter-from "$D/mb/checkpoints/checkpoint-epoch-000001" --data "$D/final7/native/fit/train.jsonl" --out "$D/$job/checkpoints" --mode v1 --epochs 1 --grad-accum 8 --task-weights '{"math":1.1,"picture":1.1}' --lr "$lr" --save-steps 128 --save-total-limit 1 --max-length 8192 >"$job"/train.log 2>&1
phase=validate
../env/bin/python -B - <<'PY'
import json,math
from pathlib import Path
p=Path(__import__('os').environ['job'])/'checkpoints'
r=json.loads((p/'report.json').read_bytes())
assert r['step']==96 and r['epoch']==1 and r['dataset_hash']=='e8b065cbc07de7267bea2551434042accb642548a331a425e9e498218c378a8c'
assert r['loaded_lora_tensors']==400 and len(r['records'])==1
rec=r['records'][0];steps=rec['steps']
assert rec['physical_gpu']==4 and rec['before']==json.load(open('mb/checkpoints/report.json'))['records'][0]['after']and rec['before']!=rec['after']
prev=json.load(open('z7native/checkpoints/report.json'))['records'][0]['steps']
assert all(x['sample_ids']==y['sample_ids'] and x['sample_token_counts']==y['sample_token_counts'] and x['supervised_tokens']==y['supervised_tokens']for x,y in zip(prev,steps))
assert json.load(open(p/'preserve.json'))['summary']['retention_rows']==256
assert len(steps)==96 and all(math.isfinite(x['loss'])and math.isfinite(x['grad_norm'])for x in steps)
assert len({u for x in steps for u in x['sample_ids']})==768
print('checked',len(steps),sum(x['supervised_tokens']for x in steps),sum(x['loss']for x in steps)/96,rec['peak_reserved'])
PY
test ! -e stop;test ! -e final7/stop
phase=merge
echo "merge $(date -Is)"
"$train" -B -u train4/train/merge_lora.py --base /data/lmfs2026/base-models/Qwen3.5-4B-Base --adapter "$D/$job/checkpoints/checkpoint" --out "$D/$job/model" --report "$D/$job/merge.json" --scale 0.8 >"$job"/merge.log 2>&1
phase=readback
../env/bin/python -B - <<'PY'
import json,hashlib
from pathlib import Path
p=Path(__import__('os').environ['job']);m=json.load(open(p/'merge.json'))
assert m['comparison']['argmax_rate']==1 and not m['residual_lora'] and m['adapter_scale']==.8
assert m['base']['files']==json.load(open('mb/merge.json'))['base']['files']
a=dict(weight=m['merged']['files']['model.safetensors'],argmax_rate=1.,clean=True)
with (p/'model/model.safetensors').open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a['weight']
assert a['weight']!=json.load(open('mb/approved.json'))['weight']
with (p/'approved.json').open('x')as f:json.dump(a,f)
print(a)
PY
phase=done
echo "done $(date -Is)"
