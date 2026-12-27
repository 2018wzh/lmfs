#!/bin/bash
set -euo pipefail
umask 077
cd /data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7/final7
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
echo 'a120e059264d5b57f40dc743c0e12ec95fa518a3725c265b6dc402259c5f0e7b  intervene.py
51753871cc5a73007bc753419535ad43ca33e5d205012a058a1e1be5b413b9b6  probe85.py' |sha256sum -c -
for i in {1..120};do if test -e ../z7ymbfree_b/exit;then break;fi; sleep 4;done
test -e ../z7ymbfree_b/exit
sleep 10
for job in mask_z7native probe85_z7native probe85_mb;do
 test "$(date +%s)" -lt "$(date -d '2026-12-25 11:50' +%s)" || break
 test ! -e ../stop;test ! -e stop
 case "$job" in
  mask_z7native) model=z7native;tool=intervene.py;n=108;;
  probe85_z7native) model=z7native;tool=probe85.py;n=24;;
  probe85_mb) model=mb;tool=probe85.py;n=24;;
 esac
 test ! -e "$job"
 echo "audit $job $(date -Is)"
 timeout -k 18 330 ../../../.venv-vllm/bin/python -B -u "$tool" 5 "$model" "$job" "$n" >"native/$job.noon.log" 2>&1
 cat "$job/finish.json";echo
 sleep 6
done
echo "done $(date -Is)"
