#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
export TZ=Asia/Shanghai
test "$1" = 1
test "$2" = comparisons
exec 7>resume_slot1.lock
flock -n 7 || exit 75
grep -q '^integrate 1 ' p2_alt/exit
grep -q 'Cancellation pressure test failed: .*generation_token_delta.* 0.0,' p2_alt/eval.log
test ! -f p2_alt/dev28/dev_v41_pending_submissions.jsonl
test ! -e p2_choice
test ! -e p2_alt_retry
free(){
 nvidia-smi -i 1 --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '{if ($1!="NVIDIA L40"||$2!="GPU-7ea835ed-bf5d-b1d1-ec4d-04d44effb0a2"||$3+0>40||$4+0!=0) bad=1} END{if(bad||NR!=1) exit 1}'
}
for tag in p2_alt_retry p2_choice;do
 ok=0
 while test "$(date +%s)" -lt "$(date -d '2026-12-25 16:00' +%s)";do
  if test -e stop_slot1;then exit 75;fi
  if free;then ok=$((ok+1));else ok=0;fi
  if test "$ok" = 2;then break;fi
  echo "waiting $tag $(date -Is)"
  sleep 30
 done
 test "$ok" = 2
 test ! -e "$tag"
 version=policy03
 if test "$tag" = p2_choice;then version=policy07;fi
 echo "start $tag $(date -Is)"
 if bash "$version/policy.sh" 1 "$tag" p2_resume anchor "$version" > "$tag.log" 2>&1;then
    grep -q '^done 0 ' "$tag/exit"
    echo "complete $tag $(date -Is)"
 else
    echo "failed $tag $(date -Is)"
    test "$tag" = p2_alt_retry && test ! -f "$tag/dev28/dev_v41_pending_submissions.jsonl" || exit 1
 fi
done
