#!/bin/bash
# Compare two completed S1 exports with S0 on one snapshot; exercise only the selected candidate.
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
exec 9>selected.lock
flock -n 9
trap 'echo "candidate verification exit=$? $(date -Is)"' EXIT
for i in $(seq 1 210);do
 if grep -q 'exit=[1-9]' s1.log;then exit 1;fi
 if grep -q '^S1 done exit=0' s1.log;then break;fi
 sleep 30
done
grep -q '^S1 done exit=0' s1.log
test ! -e selected/name
mkdir -p selected
python3 compare.py pilot full1/e1 >selected/first.json
python3 compare.py pilot full1/e2 >selected/second.json
python3 compare.py full1/e1 full1/e2 >selected/paired.json
python3 - <<'PY'
import json
from pathlib import Path
d=[json.load(open('selected/'+name+'.json')) for name in ('first','second')]
valid=[r for r in d if r['candidate']['http_400_count']==0]
assert valid
w=max(valid,key=lambda r:(r['candidate']['final_points'],-r['candidate']['output_flags']['final_empty'],-r['candidate']['final_p95_ms']))
print('Test selection only:',w['b'],w['delta'],w['cluster_95'])
Path('selected/name').write_text(w['b'])
PY
PYTHONDONTWRITEBYTECODE=1 env/bin/python -B -u live_accept.py "$(cat selected/name)"
