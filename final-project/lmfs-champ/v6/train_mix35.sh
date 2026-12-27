#!/bin/bash
set -euo pipefail
W=/sata/public/zhw/lmfs-v6
V=/sata/public/zhw/lmfs-v5
cd "$W"
test "$1" = 1
test "$2" = mix35
test ! -e mix35
test -s ap35_combine.json
for j in {1..600};do if test -s c1_vote/exit;then break;fi; sleep 10;done
grep -q '^done 0 ' c1_vote/exit
source "$W/common.sh"
export PYTHONPATH="$V/training_lib:$V/deps:$V"
python3 -B - <<'PY'
import json,hashlib
from pathlib import Path
d=json.loads(Path('ap35_combine.json').read_text())
with open('ap35/adapter_model.safetensors','rb') as f:
 h=hashlib.sha256()
 for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 assert h.hexdigest()==d['combined'] and d['modules']==200 and d['alpha_right']==.35
PY
cd "$V"
phase=merge
echo "merging $(date -Is)"
trainer/bin/python -B -u slot1/train/merge_lora.py --base "$V/pilot/merged" --adapter "$W/ap35" --out "$D/merged" --report "$D/merge.json" --scale 0.8 > "$D/merge.log" 2>&1
python3 -B -c 'import json,sys;d=json.load(open(sys.argv[1]));assert not d["residual_lora"] and d["comparison"]["argmax_rate"]==1 and d["base"]["files"]["model.safetensors"]=="023ccf4119f459dd2a2bf0f5736832cf0ef9c0819d82a8112c4133d153af6086"' "$D/merge.json"
eval_dev "$D/merged" "$D"
phase=done
