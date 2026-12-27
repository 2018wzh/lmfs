#!/bin/bash
set -euo pipefail
umask 077
cd /sata/public/zhw/lmfs-v6
test ! -e obj_title/confirm.jsonl
test ! -e chosen/p305t_title.attempt
test -s chosen/p305t_title.json
echo '3ef59bf9d45c2a090af9a623fcd38c2c5a0f9929906ccf38f09dc72e8061a1c7  confirm.py'|sha256sum -c -
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/candidate_v6_p305t_title"
for i in {1..195};do
 if grep -q '^ready p305t_title 5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3' obj_title/server.log;then break;fi
 test ! -f obj_title/exit
 sleep 4
done
grep -q '^ready p305t_title 5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3' obj_title/server.log
"$PWD/env/bin/python" -B - <<'PY'
from pathlib import Path
import json,hashlib,httpx,os
p=Path('chosen/p305t_title.json')
lock=json.loads(p.read_text())
root=Path(os.environ['PYTHONPATH'])
assert lock['tag']=='p305t_title' and lock['sha256']==hashlib.sha256((root/'manifest.sha256').read_bytes()).hexdigest()
assert lock['weights']==json.loads((root/'candidate.json').read_text())['weights_sha256']
with httpx.Client(trust_env=False,timeout=8) as c:
 assert c.get('http://127.0.0.1:18575/v1/models').json()['data'][0]['id']=='team-model'
src=Path('confirm.py').read_text()
assert src.count('18084')==1
with open('obj_title/confirm_selected.py','x') as f:f.write(src.replace('18084','18575'))
PY
set -C
date -Is > chosen/p305t_title.attempt
"$PWD/env/bin/python" -B -u obj_title/confirm_selected.py p305t_title "$PWD/obj_title/confirm.jsonl"
date -Is > obj_title/confirm.done
