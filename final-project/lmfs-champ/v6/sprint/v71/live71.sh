#!/bin/bash
# One frozen candidate. Same seed 6102 as the primary MB protocol rehearsal.
set -euo pipefail
umask 077
cd /data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
for p in vh71_a vh71_b;do
  for i in {1..225};do
    test ! -e stop;test ! -e v71/stop
    if test -s "$p/exit";then break;fi
    sleep 6
  done
  grep -q '^done 0 ' "$p/exit"
done
test "$(date +%s)" -lt "$(date -d '2026-12-25 20:00' +%s)"
test ! -e ../protocol_vh71_live
test ! -e ../candidate_v6_vh71_live
test ! -e vh71_live_profile.json
test ! -e stop;test ! -e v71/stop
echo "Paired Dev checks $(date -Is)"
python3 -B v71/report71.py
python3 -B - <<'PY'
import json
x=json.load(open('v71/paired.json'))
for name in ['vh71_a','vh71_b']:
 t=x['runs'][name]
 assert not any(t['errors'].values()) and not t['http400'] and not t['primary']['empty']
 assert t['peak_mib']*1048576<20_000_000_000
 assert t['events']['math']['counts']['flex_budget']>0
 assert sum(v['counts'].get('view_ok',0)for v in t['events'].values())>0
PY
sleep 9
export LMFS_SHARED=1 LMFS_MAX_ACTIVE=4 LMFS_QUOTA_BYTES=20000000000 LMFS_BATCH_TOKENS=4096
echo "start practice $(date -Is)"
../env/bin/python -B -u v71/prepare_live.py 4 vh71_b vh71_live accept_trace.py trace_check.py
python3 -B trace_profile.py ../protocol_vh71_live >vh71_live_profile.json
python3 -B v71/protocol_archive.py vh71_live
echo "all checked $(date -Is)"
