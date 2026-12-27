#!/bin/bash
set -euo pipefail
cd /data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7
umask 077
export TZ=Asia/Shanghai CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
gpu=$1
if [ "$gpu" = 4 ];then model=ma;else test "$gpu" = 5;model=mb;fi
for i in {1..600};do
  test ! -f stop
  if [ -e "${model}_probe/finished" ];then break;fi
  if [ -e "$model/exit" ] && ! grep -q '^done 0 ' "$model/exit";then echo 'trained candidate failed integrity; testing the admitted parent';break;fi
  sleep 6
done
test ! -e stop
test "$(date +%s)" -lt "$(date -d '2026-12-25 17:00' +%s)"
sleep 10
if [ "$gpu" = 4 ];then
 test ! -d ../protocol_sprint_g2
 ../env/bin/python -B -u prepare_live.py 4 arcprobe_a sprint_g2 accept_trace.py trace_check.py
 python3 -B trace_profile.py ../protocol_sprint_g2 >sprint_g2_profile.json
else
 test ! -e facts_b
 ../env/bin/python -B -u worker_fix03.py run 5 facts_b fix03 6101 arc,parallel,picture,facts gb >facts_b.log 2>&1
fi
echo "finished $(date -Is)"
