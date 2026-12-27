#!/bin/bash
set -euo pipefail
umask 077
P=/data/lmfs2026/wzhgjz/final_project
D=$P/v6_review_1224/sprint7
cd "$D"
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
case "$1" in
 reader|script) kind="$1"; job="z7h$1";;
 *) exit 3;;
esac
grep -q '^done 0 ' "z7$kind/exit"
test ! -e "$job"; test ! -e stop;test ! -e final7/stop
test "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)"
test "$(df -B1 --output=avail .|tail -1)" -gt 91268055040
base=/data/lmfs2026/base-models/Qwen3.5-4B-Base
origin=vh71/checkpoints/checkpoint-epoch-000001
data=final7/lessons/$kind
train="$P/.venv-train-fla/bin/python"
echo 'b44957fa8f188114a0a03b9c834c3e9521b8af74ab42a44d8bcb7bc1af98f7de  final7/train_joint.py
dfc54a43151a8a5152507697139e5b2aa39aee93c5020abb15412ad7805e84a8  final7/joint_loss.py
92e7350e689f02860bfc2a1dfe803a1d500aafb1aa1ccf4eb118bd3561bd135b  final7/h75/features.json
0537df8a32442ff87927adc2d156f53ff32e30f155e00a628d8d86cceb7586a8  final7/h75/features.npz
ed823f80581091623e377d12ed2c519fb8b48ee35ba179d8413a01c3ac6fefa8  vh71/checkpoints/checkpoint-epoch-000001/adapter_model.safetensors
87cf105a1c876b35da6f9e4f63c6606fa5a1f7d5aa847fdf071f3723b704414e  train4/train/train_lora.py
023de4e28e51ce21be6fa30ad3350f1e2e2b41533698a4c2c52898e2fd30e16d  train4/train/merge_lora.py
816378cd657822dc2aaa4a71973831b3f70af66b94e05b6e01e41092276ed098  final7/prepare_lessons.py' | sha256sum -c -
../env/bin/python -B final7/prepare_lessons.py
exec 8>../slot-4.lock;flock -n 8
for i in 1 2;do ../env/bin/python -B -c 'import worker_fix04 as w; assert w.idle(4)'; sleep 3;done
test ! -e stop;test ! -e final7/stop
test "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)"
export CUDA_VISIBLE_DEVICES=4 PYTHONPATH="$D/train4"
mkdir "$job"
phase=train
trap 'rc=$?; echo "$phase $rc $(date -Is)" >"$D/$job/exit"' EXIT
echo "$BASHPID" >"$job/pid"
echo "start $job $(date -Is)"
"$train" -B -u final7/train_joint.py --model "$base" --init-adapter-from "$D/$origin" --data "$D/$data/train.jsonl" --out "$D/$job/checkpoints" --mode v1 --epochs 1 --grad-accum 8 --task-weights '{"math":1.2}' --lr 6e-6 --save-steps 128 --save-total-limit 1 --max-length 8192 >"$job/train.log" 2>&1
phase=validate
../env/bin/python -B - "$kind" "$job" <<'PY'
from pathlib import Path
import sys,math,json,hashlib
kind,label=sys.argv[1:]
p=Path(label)
r=json.load(open(p/'checkpoints/report.json'))
meta=json.load(open('final7/lessons/manifest.json'))['arms'][kind]
assert r['step']==64 and r['epoch']==1 and r['loaded_lora_tensors']==400 and len(r['records'])==1
assert r['dataset_hash']==meta['dataset']
s=r['records'][0]
assert s['physical_gpu']==4 and s['before']!=s['after']
ref=json.load(open('vh71/checkpoints/report.json'))['records'][0]
assert s['before']==ref['after']
steps=s['steps']
assert len(steps)==64 and all(math.isfinite(t['loss'])and math.isfinite(t['grad_norm'])for t in steps)
ids=[i for t in steps for i in t['sample_ids']]
assert len(ids)==len(set(ids))==512
stats=dict(name=label,steps=len(steps),rows=len(ids),before=s['before'],after=s['after'],order=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
           tokens=sum(t['tokens']for t in steps),supervised_tokens=sum(t['supervised_tokens']for t in steps),
           loss=sum(t['loss']for t in steps)/64,peak=s['peak_reserved'],dataset=r['dataset_hash'])
prev=json.load(open('z7'+kind+'/study.json'))
assert all(prev[k]==stats[k]for k in ('order','before','tokens','supervised_tokens','dataset','rows','steps'))
assert prev['after']!=stats['after']
a=json.load(open(p/'checkpoints/hidden_metrics.json'))
assert a['arm']==kind and a['rows']==dict(joint=250,replay_ce=262)
assert len(a['per_step'])==64
assert all(a['probe_gradient'][k]>0 and a['sums'][k]>0 for k in a['mix'])
stats['weighted']={k:v*a['sums'][k]for k,v in a['mix'].items()}
stats['objective_residual']=stats['loss']*512-a['sums']['ce']-sum(stats['weighted'].values())
assert abs(stats['objective_residual'])<.001
with (p/'study.json').open('x')as f:json.dump(stats,f,indent=2)
print('training validated',stats['order'],stats['supervised_tokens'])
PY
test ! -e stop;test ! -e final7/stop
test "$(date +%s)" -lt "$(date -d '2026-12-25 17:00' +%s)"
phase=merge
echo "merge $job $(date -Is)"
"$train" -B -u train4/train/merge_lora.py --base "$base" --adapter "$D/$job/checkpoints/checkpoint-epoch-000001" --out "$D/$job/model" --report "$D/$job/merge.json" --scale 0.8 >"$job/merge.log" 2>&1
phase=compare
../env/bin/python -B - "$job" <<'PY'
import json,sys,hashlib
from pathlib import Path
p=Path(sys.argv[1])
m=json.load(open(p/'merge.json'))
assert m['comparison']['argmax_rate']==1.0 and not m['residual_lora'] and m['adapter_scale']==.8
assert m['base']['files']==json.load(open('../../runs/w9_v3_incremental_lr2e5/merge_ep1_s080.json'))['base']['files']
x={'argmax_rate':1.0,'clean':True,'weight':m['merged']['files']['model.safetensors']}
assert x['weight']!=json.load(open('vh71/approved.json'))['weight']
with (p/'model/model.safetensors').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==x['weight']
with (p/'approved.json').open('x')as f:json.dump(x,f)
print(x,flush=True)
PY
phase=done
echo "done $job $(date -Is)"
