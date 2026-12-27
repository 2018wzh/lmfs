#!/bin/bash
set -euo pipefail
umask 077
cd /data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7/final7
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1
exec 8>native/retention.lock;flock -n 8
echo "waiting for native blends $(date -Is)"
for i in {1..300}; do
 test ! -e stop;test ! -e native/stop;test ! -e ../stop
 test "$(date +%s)" -lt "$(date -d '2026-12-25 11:42' +%s)"
 if test -s ../z7native4/exit;then break;fi
 sleep 10
done
grep -q '^done 0 ' ../z7native4/exit
for name in z7retain z7retainlow;do
 sleep 10
 test ! -e "native/$name.log"
 echo "training $name $(date -Is)"
 timeout -k 30 1600 bash fit_retain.sh "$name" >"native/$name.log" 2>&1
 grep -q '^done 0 ' "../$name/exit"
 echo "fitted $name $(date -Is)"
done
echo "done $(date -Is)"
