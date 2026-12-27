#!/bin/bash
# The first launch has the strict device check. A stale utilization sample must
# never bypass either the original identity gate or the recheck in common.sh.
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
for i in {1..270};do
 if test -s p2/exit;then break;fi
 sleep 10
done
if grep -q '^done 0 ' p2/exit;then echo "normal";exit 0;fi
grep -q '^evaluate 1 ' p2/exit
test ! -e p2/dev28
test ! -e p2/eval.log
test ! -e p2_anchor
test ! -e p2_resume
sleep 12
test ! -e p2_anchor
bash resume_eval.sh 0 p2 >p2_resume.log 2>&1
bash policy02/policy.sh 0 p2_anchor p2_resume anchor policy02 >p2_anchor_retry.log 2>&1
echo "restored"
