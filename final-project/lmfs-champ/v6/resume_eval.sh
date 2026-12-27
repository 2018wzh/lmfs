#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
origin="$2"
test ! -e "${origin}_resume"
grep -q '^evaluate 1 ' "$origin/exit"
test ! -e "$origin/dev28"
test ! -e "$origin/eval.log"
python3 -B - "$origin" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
m=json.loads((p/'merge.json').read_text())
assert m['comparison']['argmax_rate']==1 and not m['residual_lora'] and (p/'merged/model.safetensors').is_file()
PY
set -- "$1" "${origin}_resume"
source /sata/public/zhw/lmfs-v6/common.sh
ln -s "$W/$origin/merged" "$D/merged"
ln -s "$W/$origin/merge.json" "$D/merge.json"
eval_dev "$W/$origin/merged" "$D"
phase=done
