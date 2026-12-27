#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
export TZ=Asia/Shanghai
exec 7>guard_wait_slot1.lock
flock -n 7 || exit 75
test ! -e p2_guard
test ! -e a4_guard
grep -q '^merge 1 ' a4/exit
python3 -B -c 'import json; d=json.load(open("a4/merge.json"));assert d["comparison"]["argmax_rate"]!=1 and d["stages"]["B_C"]["argmax_rate"]==1'
mkdir a4_guard
echo "blocked_by_export 75 $(date -Is)" > a4_guard/exit
echo "A4 excluded, independent queue will wait for an available L40 $(date -Is)"
free(){
 local row
 row=$(nvidia-smi -i 1 --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
 echo "$row" | awk -F', ' '{if ($1!="NVIDIA L40"||$2!="GPU-7ea835ed-bf5d-b1d1-ec4d-04d44effb0a2"||$3+0>40||$4+0!=0) bad=1} END{if (bad||NR!=1)exit 1}'
}
for tag in p2_guard p2_debias p2_short;do
   test ! -e "$tag"
   valid=0
   while [ "$(date +%s)" -lt "$(date -d '2026-12-25 16:30' +%s)" ];do
     if test -f stop_slot1;then exit 75;fi
     if free;then valid=$((valid+1));else valid=0;fi
     if [ "$valid" -eq 2 ];then break;fi
     echo "$tag waiting $(date -Is)"
     sleep 45
   done
   test "$valid" = 2
   v=policy04; mode=anchor
   if [ "$tag" = p2_debias ];then v=policy05;fi
   if [ "$tag" = p2_short ];then mode=forward;fi
   echo "start $tag $(date -Is)"
   bash "$v/policy.sh" 1 "$tag" p2_resume "$mode" "$v" >"$tag.log" 2>&1
   echo "done $tag $(date -Is)"
done
