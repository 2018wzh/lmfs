#!/bin/bash
set -euo pipefail
umask 077
export TZ=Asia/Shanghai CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/data/lmfs2026/wzhgjz/final_project
R=$P/v6_review_1224
cd "$R"
PY="$P/.venv-vllm/bin/python"
test "$(cat gen2_check.exit)" = 0
test "$(grep -c ': OK' gen2_check.log)" = 25
echo '385dea4c797d4b8836a53c40ca1faac48a35ce0b647ac5499e6b51a5959e8aaf  ../champion_v3_gen2/manifest.sha256'|sha256sum -c -
echo 'f737c508fac736c88a92a4303b52df42ba3ed29b6a481a9f3d996cacaf642fc0  gen2_dev_only.zip'|sha256sum -c -
if [ "$1" = preflight ];then
 test ! -e payload
 CUDA_VISIBLE_DEVICES='' "$PY" -B - <<'PY'
from pathlib import Path
import zipfile,json,hashlib
from importlib.metadata import version
assert version('vllm')=='0.35.0'
p=Path("payload")
with zipfile.ZipFile('gen2_dev_only.zip') as z:
 assert z.testzip() is None
 assert all((p/i).resolve().is_relative_to(p.resolve()) for i in z.namelist())
 z.extractall(p)
for slot in ['slot4','slot5']:
 d=p/slot
 m=d/'contracts/split_manifest.json'
 assert hashlib.sha256(m.read_bytes()).hexdigest()=='166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
 man=json.loads(m.read_text())
 ss=man['splits']
 ids=set(ss['dev'])
 assert ids==set(f.name for f in (p/'dev').iterdir()) and len(ids)==28 and ids.isdisjoint(ss['calib']+ss['locked_holdout'])
 for i in ids:
  f=p/'dev'/i/'cards.json'
  assert hashlib.sha256(f.read_bytes()).hexdigest()==man['bank_sha256'][i] and len(json.loads(f.read_text()))==16
 assert hashlib.sha256((d/'eval/eval_dev.py').read_bytes()).hexdigest()=='1ec444a3f8036b9aec66e655cb39a9c699efc7a702c52cca75f43aecc5949d3f'
 print(slot,'local Dev 28, 448, vLLM',version('vllm'))
PY
 for g in 4 5;do
  (cd "payload/slot$g"; CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" "$PY" -B -c 'import evaluate_v6,serving.launch_vllm as x;from pathlib import Path;assert Path.cwd() in Path(x.__file__).parents')
 done
 touch payload/verified
 exit 0
fi
test -e payload/verified
g=$1
case "$g" in
4) uuid=GPU-7b5daa81-aa14-2db9-e9b1-f097a3b79e9a;label=gen2_base;runner=eval/eval_dev.py;port=18714;;
5) uuid=GPU-15a61bfa-4f8b-031c-7d60-812ac363d7c8;label=gen2_policy08;runner=evaluate_v6.py;port=18715;;
*) exit 67;;
esac
test "$(date +%s)" -lt "$(date -d '2026-12-25 18:00' +%s)"
exec 8>"slot-$g.lock"
flock -n 8 || exit 75
d=$R/$label
mkdir "$d"
trap 'rc=$?; echo "$rc $(date -Is)" > "$d/exit"' EXIT
for j in 1 2;do
 nvidia-smi -i "$g" --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |awk -F', ' -v id="$uuid" '{print;if($1!="NVIDIA GeForce RTX 5090"||$2!=id||$3+0>4||$4+0>0)bad=1} END{if(bad||NR!=1)exit 1}'
 sleep 2
done
cd "$R/payload/slot$g"
export CUDA_VISIBLE_DEVICES="$g" PYTHONPATH="$PWD"
if [ "$g" = 5 ];then
 export V6_ARC_RULES=2 V6_BALANCED_CAST=1 V6_POEM_WIDTH=3 V6_VERSE_MODE=title V6_POEM_REVERSE=1 V6_POEM_EARLY=0 V6_MATH_SINGLE=guard V6_MATH_VIEWS=1 V6_CODE_TESTS=1
fi
python3 -B -c 'import socket,sys;s=socket.socket();s.bind(("127.0.0.1",int(sys.argv[1])));s.close()' "$port"
echo "$label $(date -Is)"
"$PY" -B -u "$runner" --model "$P/champion_v3_gen2/model" --split dev --manifest "$PWD/contracts/split_manifest.json" --banks "$R/payload/dev" --max-model-len 8192 --concurrency 4 --port "$port" --use-w7c-guards --enable-arc-cpu-solver --out "$d/dev28" >"$d/eval.log" 2>&1
echo "finished $(date -Is)"
