#!/bin/bash
# Gen-2 cue ablation. Keep the two 5090s independent, releases immutable.
set -euo pipefail
umask 077
P=/data/lmfs2026/wzhgjz/final_project
D=$P/v6_review_1224/sprint7
cd "$D"
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
gpu="$1"
case "$gpu" in
 4) split=a; name=ga; before=vote_a;;
 5) split=b; name=gb; before=vote_b;;
 *) exit 5;;
esac
test -f poetry_ready.json
grep -q '^0 ' prepoetry.exit
test ! -e "$name";test ! -e "${name}_full"
for tick in {1..600};do
 test ! -e stop
 if test -s "$before/exit";then break;fi
 sleep 5
done
test -s "$before/exit"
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
 data=$D/gen2_$split
 base=/data/lmfs2026/base-models/Qwen3.5-4B-Base
 origin=$P/runs/w9_v3_incremental_lr2e5/checkpoint-epoch-000001
 echo "a4099b427a0c5d460c6ea0bfd8dd88a8e4152fa6d320c8006c7d39a2425e65e4  $origin/adapter_model.safetensors"|sha256sum -c -
 "$train" -B "$data/verify.py"
 mkdir "$name"
 phase=train
 trap 'rc=$?; echo "$phase $rc $(date -Is)" >"$D/$name/exit"' EXIT
 echo "$BASHPID" > "$name/pid"
 echo "train $name $(date -Is)"
 export PYTHONPATH="$lib"
 "$train" -B -u "$lib/train/train_lora.py" --model "$base" --init-adapter-from "$origin" --data "$data/train.jsonl" --out "$D/$name/checkpoints" --mode v1 --epochs 1 --grad-accum 8 --task-weights '{"poem":1.2}' --lr 1.4e-5 --save-steps 128 --save-total-limit 1 --max-length 8192 >"$name/train.log" 2>&1
 python3 -B - "$name" "gen2_$split" "$gpu" <<'PY'
import json,sys,math
p=sys.argv[1]
x=json.load(open(p+'/checkpoints/report.json'))
assert x['step']==256 and x['epoch']==1 and x['loaded_lora_tensors']==400
assert x['dataset_hash']==json.load(open('poetry_ready.json'))[sys.argv[2]]['dataset']
r=x['records'][0]
assert len(x['records'])==1 and r['physical_gpu']==int(sys.argv[3]) and r['before']!=r['after']
assert len(r['steps'])==256 and all(math.isfinite(t['loss']) and math.isfinite(t['grad_norm']) for t in r['steps'])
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
for i in {1..40};do
 if ../env/bin/python -B -c 'import worker,sys; assert worker.idle(int(sys.argv[1]))' "$gpu";then break;fi
 sleep 5
done
../env/bin/python -B -u worker.py run "$gpu" "${name}_full" fix01 6101 arc "$name" >"${name}_full.log" 2>&1
echo "finished $name $(date -Is)"
