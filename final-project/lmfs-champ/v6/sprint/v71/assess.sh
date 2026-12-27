#!/bin/bash
set -euo pipefail
umask 077
cd /data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
grep -q '^done 0 ' vh71/exit
test ! -e stop;test ! -e v71/stop
test "$(date +%s)" -lt "$(date -d '2026-12-25 18:00' +%s)"
echo '455430332e3856ec53b35ca2f78b58ff10e41c22833283dc3b967da0a3afbb03  flex71.zip
4685a8c45faa8c274b78d9ea33a12e5186dbdaf5ceac4bd844d944527a2605e9  v71/worker.py
1827036c4a514686a798e4813204a584dfe43031acc6c1871481e7bfd6b770bb  v71/prepare_live.py'|sha256sum -c -
case "$1" in
  stage) ../env/bin/python -B v71/worker.py stage flex71 455430332e3856ec53b35ca2f78b58ff10e41c22833283dc3b967da0a3afbb03;exit 0;;
  4) id=vh71_a; seed=6101;;
  5) id=vh71_b; seed=6102;;
  *) exit 6;;
esac
test ! -d "$id"
test ! -e "$id.log"
export SPRINT_QUESTIONS=2 SPRINT_SHARED=4
echo "begin $id $(date -Is)"
../env/bin/python -B -u v71/worker.py run "$1" "$id" flex71 "$seed" arc,parallel,picture,cast,poem,riddle,facts,code,flex,images,colors,exact vh71 >"$id.log" 2>&1
grep -q '^done 0 ' "$id/exit"
echo "done $id $(date -Is)"
