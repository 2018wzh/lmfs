#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
export TZ=Asia/Shanghai
gpu=$1
after=$2
shift 2
test "$gpu" = 0 || test "$gpu" = 1
[[ "$after" =~ ^[a-zA-Z0-9_]+$ ]]
for j in {1..670};do
 if [ -s "$after/exit" ];then break;fi
 sleep 10
done
grep -q '^done 0 ' "$after/exit"
while [ "$#" -ge 4 ]; do
 t=$1; adapter=$2; mode=$3; ver=$4
 shift 4
 [[ "$t" =~ ^[a-zA-Z0-9_]+$ && "$ver" =~ ^policy[0-9][0-9]$ ]]
 test ! -e "$t"
 test ! -e "$t.log"
 test "$(date +%s)" -lt "$(date -d '2026-12-25 18:00' +%s)"
 echo "start $gpu $t $(date -Is)"
 bash "$ver/policy.sh" "$gpu" "$t" "$adapter" "$mode" "$ver" > "$t.log" 2>&1
 echo "done $t $(date -Is)"
done
