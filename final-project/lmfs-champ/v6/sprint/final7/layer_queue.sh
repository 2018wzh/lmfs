#!/bin/bash
set -euo pipefail
umask 077
cd /data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7/final7
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1
exec 8>native/layer.lock
flock -n 8
echo "waiting $(date -Is)"
for i in {1..90};do
 test ! -e stop;test ! -e ../stop;test ! -e native/stop
 if test -s ../z7yquarter_a/exit;then break;fi
 sleep 10
done
grep -q '^done 0 ' ../z7yquarter_a/exit
sleep 10
for t in z7upper z7lower z7attn;do
 test ! -e "native/$t.fit"
 test ! -e native/layers.stop ||break
 test "$(date +%s)" -lt "$(date -d '2026-12-25 11:51' +%s)" ||break
 test "$(df -B1 --output=avail .|tail -1)" -gt 85899345920 ||break
 echo "start $t $(date -Is)"
 timeout -k 30 1080 bash fit_layer.sh "$t" >"native/$t.fit" 2>&1
 grep -q '^done 0 ' "../$t/exit"
 echo "done $t $(date -Is)"
 sleep 8
done
echo "layers complete $(date -Is)"
