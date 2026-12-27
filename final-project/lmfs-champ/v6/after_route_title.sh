#!/bin/bash
# After the diagnostic route run, qualify a staged BF16 runtime on GPU 0.
set -euo pipefail
export TZ=Asia/Shanghai
cd /sata/public/zhw/lmfs-v6
test "$1" = 0
test "$2" = live_p305t_title
exec 7>after_route.lock
flock -n 7 || exit 75
ready(){
 local c=0
 while test "$(date +%s)" -lt "$(date -d '2026-12-25 16:00' +%s)";do
  if test -f stop_stage_title;then exit 75;fi
  if nvidia-smi -i 0 --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '{if ($1!="NVIDIA L40"||$2!="GPU-7680f438-f96d-00f7-766d-b0787597d204"||$3+0>40||$4+0!=0) bad=1} END{if (bad||NR!=1)exit 1}';then c=$((c+1));else c=0;fi
  if test "$c" = 2;then return 0;fi
  if test "$c" = 1;then sleep 4;else sleep 45;fi
 done
 return 75
}
echo "queue $(date -Is)"
for j in {1..1300};do
 if test -s p305_route/exit;then break;fi
 if test -f stop_stage_title;then exit 75;fi
 sleep 10
done
test -s p305_route/exit
grep -q '^done 0 ' p305t_title/exit
test ! -e "$2"
echo '7fcc0544101811d18a45633bab324b0c81acf65f5e5d6a59174fba5c7ad8bafe  candidate_v6_p305t_title/manifest.sha256'| sha256sum -c -
echo '284987ef9b5f86ffc9da2f223e913fa28bf5ef4450881177ce4dd3c998723861  accept_r4.py' | sha256sum -c -
echo '6ce3fef1eaf16db3672a9c793165aaf8c8a2410e697cfb80b8b2ed1c6afffb3a  replay_clock.py' | sha256sum -c -
ready
(
  source "$PWD/common.sh"
  phase=accept
  # Rehearsal only. Keep the one-pass independent diagnostics for the selected weights.
  export V6_CONFIRM_LOCKED=0 V6_SPECIALTIES=0
  "$W/env/bin/python" -B -u "$W/accept_r4.py" p305t_title "$D" > "$D/check.log" 2>&1
  phase=done
)
grep -q '^done 0 ' "$2/exit"
ready
test ! -e p305_code
bash policy09/policy.sh 0 p305_code p305_resume anchor policy09 > p305_code.log 2>&1
echo "finished $(date -Is)"
