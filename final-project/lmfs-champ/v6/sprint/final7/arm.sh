#!/bin/bash
set -euo pipefail
umask 077
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
P=/data/lmfs2026/wzhgjz/final_project
W=$P/v6_review_1224
D=$W/sprint7
cd "$D"
export ARM="$1"
case "$ARM" in z7ce|z7lang|z7vis) job="$ARM";; *) exit 8;; esac
test ! -e final7/stop
grep -q '^done 0 ' vh71/exit
[ ! -e "$job" ]
[ ! -e stop ]
[ "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)" ]
[ "$(df -B1 --output=avail .|tail -1)" -gt 75161927680 ]
train="$P/.venv-train-fla/bin/python"
base=/data/lmfs2026/base-models/Qwen3.5-4B-Base
origin=mb/checkpoints/checkpoint-epoch-000001
data=teaching_pair/qwen4
echo '40352ac81feab64551ec744cde636294a56c87a125ee807ea02eb04d3b7e30dd  v71/features.npz
1f7147cbccb44036bc4781ed9e9fcab6bfd3c6713256b31db43072c49ca664c5  v71/features.json
5437c0328b096d144905dbc3d160681678d78884d69db64010b4875883c52529  v71/train_hidden.py
d60ec722f7685fc5ec30f017e75562ad8538c425e15bdf940ed04f853875f23e  v71/hidden_loss.py
900fa3e4fbf3a621d760259768f0561c1c02b19fa7e92fea29b8efd80dd31ffe  mb/checkpoints/checkpoint-epoch-000001/adapter_model.safetensors
023de4e28e51ce21be6fa30ad3350f1e2e2b41533698a4c2c52898e2fd30e16d  train4/train/merge_lora.py
54de7be6938eca26dee3d1a4b18b9c19ad5ce8d098087ce604eaa2d2fb9b34e7  teaching_pair/qwen4/train.jsonl' | sha256sum -c -
(cd teaching_pair && sha256sum -c --quiet manifest.sha256)
exec 8>../slot-4.lock
flock -n 8
for i in 1 2;do
 ../env/bin/python -B -c 'import worker_fix04 as w; assert w.idle(4)'
 sleep 3
done
export CUDA_VISIBLE_DEVICES=4 PYTHONPATH="$D/train4"
mkdir "$job"
phase=preflight
trap 'rc=$?; echo "$phase $rc $(date -Is)" >"$D/$job/exit"' EXIT
echo "$BASHPID" >"$job/pid"
echo "train $job $(date -Is)"
phase=fit
"$train" -B -u final7/arms.py --model "$base" --init-adapter-from "$D/$origin" --data "$D/$data/train.jsonl" --out "$D/$job/checkpoints" --mode v1 --epochs 1 --grad-accum 8 --task-weights '{"math":1.2}' --lr 3e-6 --save-steps 128 --save-total-limit 1 --max-length 8192 >"$job/train.log" 2>&1
phase=checks
python3 -B - <<'PY'
from pathlib import Path
import json,math
import os
d=Path(os.environ['ARM'])/'checkpoints'
r=json.loads((d/'report.json').read_text())
a=json.loads((d/'hidden_metrics.json').read_text())
assert r['loaded_lora_tensors']==400 and r['step']==96 and r['epoch']==1 and r['dataset_hash']=='44a64110a2f0d0ba280ad623780f8b800eaf42a95ca429aff7d1fd7ae6e121a4'
assert len(r['records'])==1
s=r['records'][0]
assert s['physical_gpu']==4 and s['before']!=s['after']
assert len(s['steps'])==96 and len({i for t in s['steps'] for i in t['sample_ids']})==768 and all(math.isfinite(t['loss']) and math.isfinite(t['grad_norm'])for t in s['steps'])
assert a['rows']==dict(language=421,visual=347)
assert all(a['sums'][k]>0 and a['probe_gradient'][k]>0 for k in ('visual','language'))
PY
python3 -B final7/arms.py check "$job"
test ! -e stop; test ! -e final7/stop
phase=merge
echo "merge $job $(date -Is)"
"$train" -B -u train4/train/merge_lora.py --base "$base" --adapter "$D/$job/checkpoints/checkpoint-epoch-000001" --out "$D/$job/model" --report "$D/$job/merge.json" --scale 0.8 >"$job/merge.log" 2>&1
phase=compare
python3 -B - <<'PY'
import json
from pathlib import Path
import os
p=Path(os.environ['ARM'])
m=json.loads((p/'merge.json').read_bytes())
assert m['comparison']['argmax_rate']==1.0 and not m['residual_lora'] and m['adapter_scale']==.8
assert m['base']['files']==json.load(open('../../runs/w9_v3_incremental_lr2e5/merge_ep1_s080.json'))['base']['files']
x={'argmax_rate':1.0,'clean':True,'weight':m['merged']['files']['model.safetensors']}
assert x['weight']!='0e40a57cdb24ae5c5a63fca974e61fd41dbf526c91186f6a72d28309a3e08ef6'
(p/'approved.json').write_text(json.dumps(x))
print(x,flush=True)
PY
phase=done
echo "training and merge accepted $(date -Is)"
