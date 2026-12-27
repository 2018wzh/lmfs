#!/bin/bash
# Full-grid readable vs explicit matrix ablation. Keep the two 5090s independent, releases immutable.
set -euo pipefail
umask 077
P=/data/lmfs2026/wzhgjz/final_project
D=$P/v6_review_1224/sprint7
cd "$D"
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
gpu="$1"
case "$gpu" in
 4) split=readable; name=mc; before=../protocol_sprint_mb4;;
 5) split=matrix; name=md; before=mb_shared_2;;
 *) exit 5;;
esac
test -f grid_ready.json
test "$(cat grid_pre.exit)" = 0
test ! -e "$name";test ! -e "${name}_full"
for tick in {1..600};do
 test ! -e stop;test ! -e grid_stage.stop
 if test -s "$before/exit";then break;fi
 sleep 5
done
test -s "$before/exit"
grep -Eq '^done 0( |$)' "$before/exit"
test ! -e grid_stage.stop
sleep 10
grep -q '^done 0 ' gb/exit
test "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)"
test "$(df -B1 --output=avail .|tail -1)" -gt 75161927680
(
 exec 8>"../slot-$gpu.lock"
 flock -w 90 8
 for i in 1 2;do
  ../env/bin/python -B -c 'import worker,sys; assert worker.idle(int(sys.argv[1]))' "$gpu"
  sleep 3
 done
 export CUDA_VISIBLE_DEVICES=$gpu
 train=$P/.venv-train-fla/bin/python
 lib=$D/train$gpu
 data=$D/grid_pair/$split
 base=/data/lmfs2026/base-models/Qwen3.5-4B-Base
 origin=$D/gb/checkpoints/checkpoint-epoch-000001
 echo "79369e0d20ac832c6df02573aa349df271ed91a222bc0ef1954d46f5c1df54c3  $origin/adapter_model.safetensors"|sha256sum -c -
 "$train" -B "$D/grid_pair/verify.py" --gen2-a "$D/gen2_a"
 mkdir "$name"
 phase=train
 trap 'rc=$?; echo "$phase $rc $(date -Is)" >"$D/$name/exit"' EXIT
 echo "$BASHPID" > "$name/pid"
 echo "train $name $(date -Is)"
 export PYTHONPATH="$lib"
 "$train" -B -u "$lib/train/train_lora.py" --model "$base" --init-adapter-from "$origin" --data "$data/train.jsonl" --out "$D/$name/checkpoints" --mode v1 --epochs 1 --grad-accum 8 --task-weights '{"math":1.2}' --lr 8e-6 --save-steps 128 --save-total-limit 1 --max-length 8192 >"$name/train.log" 2>&1
 python3 -B - "$name" "$split" "$gpu" <<'PY'
import json,sys,math
p=sys.argv[1]
x=json.load(open(p+'/checkpoints/report.json'))
assert x['step']==96 and x['epoch']==1 and x['loaded_lora_tensors']==400
assert x['dataset_hash']==json.load(open('grid_ready.json'))[sys.argv[2]]['dataset']
r=x['records'][0]
assert len(x['records'])==1 and r['physical_gpu']==int(sys.argv[3]) and r['before']!=r['after']
assert len(r['steps'])==96 and all(math.isfinite(t['loss']) and math.isfinite(t['grad_norm']) for t in r['steps'])
PY
 phase=merge
 echo "merge $name $(date -Is)"
 "$train" -B -u "$lib/train/merge_lora.py" --base "$base" --adapter "$D/$name/checkpoints/checkpoint-epoch-000001" --out "$D/$name/model" --report "$D/$name/merge.json" --scale 0.8 >"$name/merge.log" 2>&1
 python3 -B - "$name" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
m=json.loads((p/'merge.json').read_text())
assert m['comparison']['argmax_rate']==1.0 and not m['residual_lora'] and m['adapter_scale']==.8
assert m['base']['files']==json.load(open('../../runs/w9_v3_incremental_lr2e5/merge_ep1_s080.json'))['base']['files']
x={'argmax_rate':1.0,'clean':True,'weight':m['merged']['files']['model.safetensors']}
(p/'approved.json').write_text(json.dumps(x))
PY
 phase=done
)
grep -q '^done 0 ' "$name/exit"
for i in {1..60};do
 if ../env/bin/python -B -c 'import worker,sys; assert worker.idle(int(sys.argv[1]))' "$gpu" 2>/dev/null; then
  sleep 6
  if ../env/bin/python -B -c 'import worker,sys; assert worker.idle(int(sys.argv[1]))' "$gpu" 2>/dev/null;then break;fi
 fi
 sleep 4
done
SPRINT_SHARED=4 SPRINT_QUESTIONS=2 ../env/bin/python -B -u worker_fix04.py run "$gpu" "${name}_full" fix04 6102 arc,parallel,picture "$name" >"${name}_full.log" 2>&1
echo "finished $name $(date -Is)"
