#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
export TZ=Asia/Shanghai
exec 7>after_title.lock
flock -n 7 || exit 75
for i in {1..1000};do
 if [ -s p305t/exit ] || grep -q '^stop: existing poem score >=55' p305t.log;then break;fi
 sleep 10
done
if [ -s p305t/exit ];then
 grep -q '^done 0 ' p305t/exit
 for mode in title anchor;do
  tag="p305t_$mode"
  test ! -e "$tag"
  echo "$tag $(date -Is)"
  bash policy08/policy.sh 0 "$tag" p305t "$mode" policy08 >"$tag.log" 2>&1
 done
else
 grep -q '^stop: existing poem score >=55' p305t.log
fi
for version in policy04 policy06;do
 tag="p2_same_${version}"
 test ! -e "$tag"
 echo "$tag $(date -Is)"
 bash "$version/policy.sh" 0 "$tag" p2_resume anchor "$version" >"$tag.log" 2>&1
done
echo "done $(date -Is)"
