#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
case "$1" in
0) b=ref_b4;;
1) b=ref_a3;;
*)exit 2;;
esac
m="m$1"
for tag in "${m}_k4" "${b}_k4";do test ! -e "$tag";done
echo "$1 waiting for $m $(date -Is)"
bash policy_v2.sh "$1" "${m}_k4" "$m" forward policy01
echo "integrated $m $(date -Is)"
bash policy_v2.sh "$1" "${b}_k4" "$b" forward policy01
echo "finished $b $(date -Is)"
