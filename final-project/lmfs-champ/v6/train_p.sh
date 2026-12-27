#!/bin/bash
set -euo pipefail
W=/sata/public/zhw/lmfs-v6
V=/sata/public/zhw/lmfs-v5
cd "$W"
case "$2" in
p0) source_hash=f9374ae9b20fe7fba821c0d6ad30adeabd014c210a6b3203044f108af98dd70b; ref=ref_b4; test "$1" = 0;;
p1) source_hash=1a25648bb0bc2d98ecb9ec4f1ddc6c578a116bd3092279266e44690ef2f23b64; ref=ref_a3; test "$1" = 1;;
*) exit 10;;
esac
pool="$W/pools/$2"
test ! -e "$W/$2"
echo "$source_hash  $pool/train.jsonl" | sha256sum -c -
[ "$(wc -l < "$pool/train.jsonl")" -eq 2400 ]
echo '7b0415d6dcfe504bcfa900b12abb0b5fcfbd42d6dfc47292ac16a01b9770433d  /sata/public/zhw/lmfs-v5/b4_run/checkpoint-epoch-000002/adapter_model.safetensors'|sha256sum -c -
if ! [ -e "$pool/images" ]; then ln -s "$V/b4/images" "$pool/images";fi
test "$(realpath "$pool/images")" = "$(realpath "$V/b4/images")"
cd "$V"
export PYTHONPATH="$V/training_lib:$V/deps:$V" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
sed "s|base=Path('data')|base=Path('$pool')|" check_data.py > "$pool/pre.py"
echo "preflight $(date -Is)"
CUDA_VISIBLE_DEVICES='' trainer/bin/python -B -u "$pool/pre.py" train.jsonl >"$pool/pre.log" 2>&1
tail -1 "$pool/pre.log"
for j in {1..120}; do
 if [ -s "$W/$ref/exit" ];then break;fi
 sleep 10
done
grep -q '^done 0 ' "$W/$ref/exit"
sleep 2
source "$W/common.sh"
cd "$V"
phase=train
echo "training $gpu $tag $(date -Is)"
trainer/bin/python -B -u train/train_lora.py --model "$V/pilot/merged" --init-adapter-from "$V/b4_run/checkpoint-epoch-000002" --data "$pool/train.jsonl" --out "$D/model_run" --epochs 1 --lr 2e-5 --grad-accum 8 --save-steps 149 --save-total-limit 1 --task-weights '{"poem":1.5}' > "$D/train.log" 2>&1
python3 -c 'import sys,json; d=json.load(open(sys.argv[1])); assert d["step"]==300 and d["epoch"]==1 and d["loaded_lora_tensors"]==400' "$D/model_run/report.json"
phase=merge
echo "$phase $tag $(date -Is)"
if test "$gpu" = 0;then m=train/merge_control.py;else m=slot1/train/merge_lora.py;fi
trainer/bin/python -B -u "$m" --base "$V/pilot/merged" --adapter "$D/model_run/checkpoint-epoch-000001" --out "$D/merged" --report "$D/merge.json" --scale 0.8 >"$D/merge.log" 2>&1
python3 -c 'import sys,json;d=json.load(open(sys.argv[1]));assert not d["residual_lora"] and d["comparison"]["argmax_rate"]==1 and d["base"]["files"]["model.safetensors"]=="023ccf4119f459dd2a2bf0f5736832cf0ef9c0819d82a8112c4133d153af6086"' "$D/merge.json"
eval_dev "$D/merged" "$D"
phase=done
