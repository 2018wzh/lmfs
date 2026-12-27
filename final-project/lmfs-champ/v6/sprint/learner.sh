#!/bin/bash
set -euo pipefail
cd /data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7
umask 077
gpu=$1
case "$gpu" in
 4) parent=ma;;
 5) parent=mb;;
 *) exit 6;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
q="${parent}_full"
for i in {1..720};do
 [ ! -e stop ]
 [ ! -s "$q/exit" ]||break
 sleep 6
done
grep -q '^done 0 ' "$q/exit"
test ! -e "${parent}_probe"
test "$(date +%s)" -lt "$(date -d '2026-12-25 17:00' +%s)"
sleep 10
../../.venv-vllm/bin/python -B -u learner_probe.py "$gpu" "$parent" "${parent}_probe"
echo "finished $(date -Is)"
