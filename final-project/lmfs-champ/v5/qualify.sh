#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
exec 9>qualify.lock
flock -n 9
trap 'echo "qualification exit=$? $(date -Is)"' EXIT
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
for i in $(seq 1 200);do
 if grep -q 'exit=[1-9]' b4.log b5.log; then exit 1;fi
 if grep -q '^B4 done exit=0' b4.log && grep -q '^B5 done exit=0' b5.log; then break;fi
 sleep 20
done
grep -q '^B4 done exit=0' b4.log
grep -q '^B5 done exit=0' b5.log
python3 choose.py
model=$(python3 -c 'import json;print(json.load(open("review7/frozen.json"))["candidate"]["folder"])')
if [ "$model" != 'arc_only' ]; then
  nohup env CUDA_VISIBLE_DEVICES=1 ../lmfs-champ-v3/.venv-vllm/bin/python -B -u object_service.py "$model" 9>&- >qualification/object.log 2>&1 </dev/null &
  echo "20Q service pid=$!"
fi
CUDA_VISIBLE_DEVICES=0 ../lmfs-champ-v3/.venv-vllm/bin/python -B -u review_driver.py >qualification/review.log 2>&1
if [ "$model" != 'arc_only' ]; then
  CUDA_VISIBLE_DEVICES=0 env/bin/python -B -u live_accept.py "$model" >"$model/live.log" 2>&1
fi
