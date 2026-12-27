#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
test "$1" = 0 && test "$2" = obj_title || exit 64
tag=p305t_title
test ! -e chosen/p305t_title.json
test ! -e chosen/p305t_title.attempt
grep -q '^done 0 ' audit_title/exit
grep -q '^done 0 ' live_p305t_title/exit
test -f object_server.py
echo '7fcc0544101811d18a45633bab324b0c81acf65f5e5d6a59174fba5c7ad8bafe  candidate_v6_p305t_title/manifest.sha256'|sha256sum -c -
source "$PWD/common.sh"
phase=select
mkdir -p chosen
python3 -B - <<'PY'
from pathlib import Path
import json,hashlib
root=Path('candidate_v6_p305t_title')
m=json.loads((root/'candidate.json').read_text())
assert m['weights_sha256']=='5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3'
for stage in ('live_p305t_title','audit_title'):
 s=json.load(open(stage+'/result.json'))
 assert s['tag']=='p305t_title' and s['weights']==m['weights_sha256']
 assert s['health'] and s['ports_closed'] and s['timeouts']==s['illegal']==s['paid']==0
assert json.load(open('audit_title/action_counts.json'))['stale']=={'buzz':48}
with open('chosen/p305t_title.json','x') as f:
 json.dump(dict(tag='p305t_title',weights=m['weights_sha256'],sha256=hashlib.sha256((root/'manifest.sha256').read_bytes()).hexdigest(),policy=m['policy'],qualification='staged BF16 candidate for independent diagnostics. No reuse for training.'),f,indent=2)
PY
phase=object
guard
"$W/env/bin/python" -B -u "$W/object_server.py" p305t_title "$D" > "$D/server.log" 2>&1
phase=done
