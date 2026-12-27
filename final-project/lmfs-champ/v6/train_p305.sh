#!/bin/bash
set -euo pipefail
W=/sata/public/zhw/lmfs-v6
V=/sata/public/zhw/lmfs-v5
cd "$W"
test "$1" = 0; test "$2" = p305
source_hash=2bf02ba1befbfbbbb70468dc24a99db1ca4819c2f395796e67dcc57452107ee5
ref=transfer
pool="$W/pools/$2"
test ! -e "$W/$2"
echo "$source_hash  $pool/train.jsonl" | sha256sum -c -
[ "$(wc -l < "$pool/train.jsonl")" -eq 3072 ]
echo '87878ba3bcede82138d25c8443fde8e48e318e8016ca993e32608efc222f5bf5  /sata/public/zhw/lmfs-v6/p2/model_run/checkpoint-epoch-000001/adapter_model.safetensors'|sha256sum -c -
if ! [ -e "$pool/images" ]; then ln -s "$V/b4/images" "$pool/images";fi
test "$(realpath "$pool/images")" = "$(realpath "$V/b4/images")"
cd "$V"
export PYTHONPATH="$V/training_lib:$V/deps:$V" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
sed "s|base=Path('data')|base=Path('$pool')|" check_data.py > "$pool/pre.py"
echo "preflight $(date -Is)"
CUDA_VISIBLE_DEVICES='' trainer/bin/python -B -u "$pool/pre.py" train.jsonl >"$pool/pre.log" 2>&1
tail -1 "$pool/pre.log"
for j in {1..990}; do
 if [ -s "$W/$ref/exit" ];then break;fi
 sleep 10
done
test -s "$W/$ref/exit"
# This branch uses only P2, never the result of transfer. A failed pilot must not strand it.
sleep 2
source "$W/common.sh"
cd "$V"
phase=train
echo "training $gpu $tag $(date -Is)"
trainer/bin/python -B -u train/train_lora.py --model "$V/pilot/merged" --init-adapter-from "/sata/public/zhw/lmfs-v6/p2/model_run/checkpoint-epoch-000001" --data "$pool/train.jsonl" --out "$D/model_run" --epochs 1 --lr 1.6e-5 --grad-accum 8 --save-steps 385 --save-total-limit 1 --task-weights '{"poem":1.35}' > "$D/train.log" 2>&1
python3 -c 'import sys,json; d=json.load(open(sys.argv[1])); assert d["step"]==384 and d["epoch"]==1 and d["loaded_lora_tensors"]==400' "$D/model_run/report.json"
phase=merge
echo "$phase $tag $(date -Is)"
if test "$gpu" = 0;then m=train/merge_control.py;else m=slot1/train/merge_lora.py;fi
trainer/bin/python -B -u "$m" --base "$V/pilot/merged" --adapter "$D/model_run/checkpoint-epoch-000001" --out "$D/merged" --report "$D/merge.json" --scale 0.8 >"$D/merge.log" 2>&1
python3 -c 'import sys,json;d=json.load(open(sys.argv[1]));assert not d["residual_lora"] and d["comparison"]["argmax_rate"]==1 and d["base"]["files"]["model.safetensors"]=="023ccf4119f459dd2a2bf0f5736832cf0ef9c0819d82a8112c4133d153af6086"' "$D/merge.json"
eval_dev "$D/merged" "$D"
phase=done
