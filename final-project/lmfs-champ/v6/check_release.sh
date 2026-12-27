#!/bin/bash
# Extra protocol checks on a previously staged model. The one-pass confirmation is not selected here.
set -euo pipefail
export TZ=Asia/Shanghai
cd /sata/public/zhw/lmfs-v6
test "$1" = 0 && test "$2" = audit_title || exit 64
exec 7>audit_title.lock
flock -n 7 || exit 75
test ! -e audit_title
test -s live_p305t_title/result.json
grep -q '^done 0 ' live_p305t_title/exit
echo "pending $(date -Is)"
for t in {1..1550};do
  if test -e stop_audit;then exit 75;fi
  if test -s p305_relations/exit;then break;fi
  sleep 10
done
test -s p305_relations/exit
echo '7fcc0544101811d18a45633bab324b0c81acf65f5e5d6a59174fba5c7ad8bafe  candidate_v6_p305t_title/manifest.sha256' | sha256sum -c -
echo 'd71dcdc3d220397778945a37ae3e6f40ecae82c612705b6b25dd3e04e98e26ad  accept_r5.py'|sha256sum -c -
echo '9414fc69b3461e8c2cb6ee5c821e2939fed30399b8a5f87c9f965ef0cc031690  replay_audit.py'|sha256sum -c -
n=0
while test "$(date +%s)" -lt "$(date -d '2026-12-25 16:00' +%s)";do
  if test -e stop_audit;then exit 75;fi
  if nvidia-smi -i 0 --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '{if ($1!="NVIDIA L40"||$2!="GPU-7680f438-f96d-00f7-766d-b0787597d204"||$3+0>40||$4+0!=0) bad=1} END{if(bad||NR!=1) exit 1}';then n=$((n+1));else n=0;fi
  if test "$n" = 2;then break;fi
  if test "$n" = 1;then sleep 4;else sleep 45;fi
done
test "$n" = 2
source "$PWD/common.sh"
phase=protocol
export V6_CONFIRM_LOCKED=0 V6_SPECIALTIES=1
"$W/env/bin/python" -B -u "$W/accept_r5.py" p305t_title "$D" > "$D/check.log" 2>&1
phase=done
