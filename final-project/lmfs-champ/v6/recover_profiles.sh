#!/bin/bash
# Resume the P305 scoring pair after a rejected start, without overriding any GPU guard.
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
exec 7>public_profiles.lock
flock -n 7 || exit 75
export TZ=Asia/Shanghai
umask 077
mkdir -p failed_starts
for spec in p305_anchor:policy04 p305_aug:policy05; do
 tag=${spec%:*}
 version=${spec#*:}
 if [ -s "$tag/exit" ] && grep -q '^done 0 ' "$tag/exit";then continue;fi
 for visit in {1..4};do
  if test -d "$tag";then
   test -s "$tag/exit"
   test ! -e "$tag/dev28/dev_v41_pending_submissions.jsonl"
   test ! -e "$tag/dev28/dev_v41_summary.json"
   if ! grep -q "GPU 0 is occupied" "$tag/eval.log" 2>/dev/null;then
    grep -q '^initial ' "$tag/exit" || exit 3
   fi
   python3 -B - "$tag" <<'PY'
import sys,time
from pathlib import Path
base=Path.cwd().resolve()
s=base/sys.argv[1]
assert s.name in ('p305_anchor','p305_aug') and s.resolve().parent==base
d=base/'failed_starts'/(s.name+'_'+str(time.time_ns()))
assert not d.exists() and d.parent.resolve()==base/'failed_starts'
s.rename(d)
PY
  fi
  stable=0
  while [ "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)" ];do
   test ! -e stop_p305_wait
   if nvidia-smi -i 0 --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '{if($1!="NVIDIA L40"||$2!="GPU-7680f438-f96d-00f7-766d-b0787597d204"||$3+0>40||$4+0!=0)bad=1}END{if(bad||NR!=1)exit 1}';then stable=$((stable+1));else stable=0;fi
   if test "$stable" -ge 2;then break; fi
   echo "$tag waiting $stable $(date -Is)"
   if [ "$stable" = 0 ];then sleep 35;else sleep 4;fi
  done
  test "$stable" -ge 2
  echo "$tag: attempt $visit $(date -Is)"
  if bash "$version/policy.sh" 0 "$tag" p305_resume anchor "$version" >"$tag-retry-$visit.log" 2>&1;then break;fi
 done
 grep -q '^done 0 ' "$tag/exit"
done
echo "completed $(date -Is)"
