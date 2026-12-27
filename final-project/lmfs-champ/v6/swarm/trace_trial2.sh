#!/bin/bash
# Isolated loopback trial. Never send snapshots to other systems.
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
export TZ=Asia/Shanghai
exec 7>trace_trial.lock
flock -n 7 || exit 75
test ! -e trace_qa2
for i in {1..80};do if grep -q '^verified 34 ' trace_build2.log;then break;fi;sleep 5;done
grep -q '^verified 34 9f39d594b424af8810852b304db4fc45b297b2a8fbfa946101ad4656610ef087' trace_build2.log
echo '9f39d594b424af8810852b304db4fc45b297b2a8fbfa946101ad4656610ef087  candidate_v6_p305t_trace2/manifest.sha256'|sha256sum -c -
echo '9414fc69b3461e8c2cb6ee5c821e2939fed30399b8a5f87c9f965ef0cc031690  replay_audit.py' | sha256sum -c -
echo '6ce3fef1eaf16db3672a9c793165aaf8c8a2410e697cfb80b8b2ed1c6afffb3a  replay_clock.py' | sha256sum -c -
declare -a idle=(0 0)
ids=(GPU-7680f438-f96d-00f7-766d-b0787597d204 GPU-7ea835ed-bf5d-b1d1-ec4d-04d44effb0a2)
slot=''
for round in {1..25};do
 test ! -e stop_trace_qa2 || exit 75
 for idx in 0 1;do
  if nvidia-smi -i "$idx" --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v id="${ids[$idx]}" '{if ($1!="NVIDIA L40"||$2!=id||$3+0>40||$4+0!=0) bad=1} END{if(bad||NR!=1)exit 1}' && flock -n "gpu-$idx.lock" true; then
   idle[$idx]=$((idle[idx]+1))
  else
   idle[$idx]=0
  fi
  if [ "${idle[$idx]}" -ge 5 ];then slot=$idx;break;fi
 done
 echo "$(date -Is) idle ${idle[0]} ${idle[1]}"
 [ -z "$slot" ] || break
 sleep 30
done
test -n "$slot" || exit 75
source "$PWD/common.sh" "$slot" trace_qa2
phase=trace
export LMFS_L40_SLOT="$gpu" V6_CONFIRM_LOCKED=0 V6_SPECIALTIES=0
"$W/env/bin/python" -B -u "$W/accept_trace2.py" p305t_trace2 "$D" >"$D/check.log" 2>&1
phase=inspect
CUDA_VISIBLE_DEVICES='' python3 -B "$W/trace_check2.py" "$D" >"$D/trace_summary.json" 2>"$D/inspect.log"
phase=done
