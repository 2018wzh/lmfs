#!/bin/bash
set -euo pipefail
umask 077
P=/data/lmfs2026/wzhgjz/final_project
D=$P/v6_review_1224/sprint7
cd "$D"
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
test ! -e z7mid;test ! -e stop;test ! -e final7/stop
test "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)"
test "$(df -B1 --output=avail .|tail -1)" -gt 81604378624
echo '05e60c1895d1e694fb35b611dd84443e2b55fb2bca091f5380d606be95d214d7  final7/midpoint.py
023de4e28e51ce21be6fa30ad3350f1e2e2b41533698a4c2c52898e2fd30e16d  train4/train/merge_lora.py'|sha256sum -c -
exec 8>../slot-4.lock;flock -n 8
for i in 1 2;do ../env/bin/python -B -c 'import worker_fix04 as w;assert w.idle(4)';sleep 3;done
export CUDA_VISIBLE_DEVICES=4 PYTHONPATH="$D/train4"
train="$P/.venv-train-fla/bin/python"
mkdir z7mid
phase=midpoint
trap 'rc=$?;echo "$phase $rc $(date -Is)" >"$D/z7mid/exit"' EXIT
"$train" -B final7/midpoint.py mix
test ! -e stop;test ! -e final7/stop
phase=export
"$train" -B -u train4/train/merge_lora.py --base /data/lmfs2026/base-models/Qwen3.5-4B-Base --adapter "$D/z7mid/adapter" --out "$D/z7mid/model" --report "$D/z7mid/merge.json" --scale 0.8 >z7mid/merge.log 2>&1
phase=verify
../env/bin/python -B final7/midpoint.py verify
phase=done
