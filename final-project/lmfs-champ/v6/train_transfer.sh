#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
test "$1" = 0;test "$2" = transfer
test ! -e transfer
for i in {1..750};do if test -s d1_guard/exit;then break;fi;sleep 10;done
grep -q '^done 0 ' d1_guard/exit
source "$PWD/common.sh"
export PYTHONPATH="$V/training_lib:$V/deps:$V:$W"
cd "$V"
echo '73275eeb461c7482547cb635291ded7fb1da75ad539450cb57945a8f24bae3eb  /sata/public/zhw/lmfs-v6/transfer6.py' | sha256sum -c -
phase=training_pilot
echo "training-only diagnostic $(date -Is)"
"$V/trainer/bin/python" -u -B "$W/transfer6.py" "$D" 128 >"$D/train.log" 2>&1
python3 -c 'import json,sys;x=json.load(open(sys.argv[1]));assert x["training_side_only"] and x["phase"] in ["done","stop_insufficient_experts"];print(x["phase"],x["check"])' "$D/report.json"
phase=done
