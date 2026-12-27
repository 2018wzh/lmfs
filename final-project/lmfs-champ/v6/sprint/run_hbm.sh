#!/bin/bash
set -euo pipefail
umask 077
cd /data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7
export TZ=Asia/Shanghai CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
test ! -e hbm4
exec 7>hbm_runner.lock
flock -n 7 || exit 75
slot=''
while test "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)";do
 test ! -e stop
 for gpu in 5 4;do
  if test "$gpu" = 5;then gate=facts_b/exit;else gate=../protocol_sprint_g2/exit;fi
  test -s "$gate"||continue
  if ../env/bin/python -B -c 'import worker_fix03 as w,sys; assert w.idle(int(sys.argv[1]))' "$gpu" 2>/dev/null && flock -n "../slot-$gpu.lock" true;then
   slot=$gpu
   break
  fi
 done
 test -z "$slot" ||break
 sleep 7
done
test -n "$slot"
export CUDA_VISIBLE_DEVICES="$slot"
echo "slot $slot $(date -Is)"
sleep 5
LMFS_MAX_ACTIVE=4 ../../.venv-vllm/bin/python -B -u shared_bench.py "$slot" hbm4 gb
date -Is
