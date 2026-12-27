#!/bin/bash
set -euo pipefail
umask 077
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
case "$1" in
 l)
  test "$(pwd -P)" = /sata/public/zhw/lmfs-v6/sprint7/final7
  exe=/sata/public/zhw/lmfs-champ-v3/.venv-vllm/bin/python
  gpu=0; model=p305t; prior=l40_roles2.log; marker=' done$';;
 4|5)
  test "$(pwd -P)" = /data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7/final7
  exe=/data/lmfs2026/wzhgjz/final_project/.venv-vllm/bin/python
  gpu=$1
  if test "$gpu" = 4;then model=mb;else model=vh71;fi
  prior=swap$gpu.log;marker="swap complete $gpu$";;
 *) exit 7;;
esac
exec 8>"early_$model.lock";flock -n 8
echo 'ebec55e38c06da5db4c510700af0e992e73a5fd1aab7d4e967f690368b4be699  early_probe.py
57a1b759d8af11a8707ada6db4153f90933564d6e9b5ce9b1932a231a0fa5dae  early.zip'|sha256sum -c -
echo "waiting $prior $(date -Is)"
while true;do
 test ! -e stop;test ! -e ../stop
 test "$(date +%s)" -lt "$(date -d '2026-12-25 11:40' +%s)"
 if test -s "$prior" && tail -1 "$prior"|grep -q "$marker";then break;fi
 sleep 60
done
sleep 15
test ! -e stop;test ! -e ../stop
test ! -e "early_$model"
timeout -k 30 3100 "$exe" -B -u early_probe.py "$gpu" "$model" "early_$model"
test -s "early_$model/finish.json"
echo "completed $gpu $(date -Is)"
