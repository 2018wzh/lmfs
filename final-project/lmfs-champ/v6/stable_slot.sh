#!/bin/bash
# The first free spell on the shared 1 card may just be a gap between other jobs.
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
export TZ=Asia/Shanghai
test "$1" = 1 && test "$2" = stable_slot || exit 64
exec 7>stable_slot.lock
flock -n 7 || exit 75
test ! -e p305t_anchor_rep
test ! -e p305t_title_rep
test ! -e p305t_joint
grep -q '^done 0 ' p305t_title/exit
grep -q '^done 0 ' p305t_anchor/exit
grep -Fq 'L40 GPU 1 is occupied' p2_choice/eval.log
test ! -e p2_choice/dev28/dev_v41_pending_submissions.jsonl
free(){
  nvidia-smi -i "$1" --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
   awk -F', ' -v id="$2" '{if ($1!="NVIDIA L40"||$2!=id||$3+0>40||$4+0!=0) bad=1} END{if(bad||NR!=1)exit 1}'
}
wait_stable(){
  local n=0 end
  end=$(date -d '2026-12-25 15:00' +%s)
  while test "$(date +%s)" -lt "$end";do
    test ! -e stop_slot1 || exit 75
    if free 1 GPU-7ea835ed-bf5d-b1d1-ec4d-04d44effb0a2;then n=$((n+1));else n=0;fi
    if test "$n" -ge 5;then card=1;return;fi
    if test -s audit_title/exit && free 0 GPU-7680f438-f96d-00f7-766d-b0787597d204;then
      sleep 5
      if free 0 GPU-7680f438-f96d-00f7-766d-b0787597d204;then card=0;return;fi
    fi
    echo "waiting $name idle $n/5 $(date -Is)"
    sleep 30
  done
  exit 75
}
trial(){
  local name=$1 adapter=$2 mode=$3 version=$4 tag retry card
  for retry in 0 1 2;do
    tag=$name
    if test "$retry" != 0;then tag="${name}_try$retry";fi
    test ! -e "$tag"
    test ! -e "$tag.log"
    wait_stable
    echo "start $card $tag $(date -Is)"
    if bash "$version/policy.sh" "$card" "$tag" "$adapter" "$mode" "$version" > "$tag.log" 2>&1;then
      grep -q '^done 0 ' "$tag/exit"
      echo "complete $card $tag $(date -Is)"
      return 0
    fi
    test ! -f "$tag/dev28/dev_v41_pending_submissions.jsonl" || exit 1
    if ! grep -q '^initial 1 ' "$tag/exit" && ! grep -qE 'is occupied|Cancellation pressure test failed: .*generation_token_delta.* 0.0,' "$tag/eval.log";then exit 1;fi
    echo "occupied or early cancellation probe on $card $tag $(date -Is)"
  done
  exit 1
}
trial p305t_anchor_rep p305t anchor policy08
trial p305t_title_rep p305t title policy08
trial p305t_joint p305t title policy12
trial p2_choice_rep p2_resume anchor policy07
trial p2_alt_rep p2_resume anchor policy03
echo "complete $(date -Is)"
