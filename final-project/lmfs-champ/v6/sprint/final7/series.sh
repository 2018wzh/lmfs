#!/bin/bash
set -euo pipefail
umask 077
cd /data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
test -s final7/vh71.metrics.json
exec 9>final7/series.lock
flock -n 9
for candidate in "$@"; do
 case "$candidate" in z7ce|z7lang|z7vis) ;; *) exit 7;; esac
 test ! -e "$candidate"
 test ! -e "final7/$candidate.fit.log"
 test ! -e stop; test ! -e final7/stop
 test "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)"
 echo "$(date -Is) start $candidate"
 timeout -k 30s 2100s bash final7/arm.sh "$candidate" >"final7/$candidate.fit.log" 2>&1
 grep -q '^done 0 ' "$candidate/exit";test -s "$candidate/approved.json"
 echo "$(date -Is) complete $candidate"
 sleep 6
done
echo "$(date -Is) done"
