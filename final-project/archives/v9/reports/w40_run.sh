set -euo pipefail
cd /ai/lmfs2026/gjzwzh/v8
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID V9_DEFAULT=1 PYTHONDONTWRITEBYTECODE=1
source ./activate_v8.sh
D=/tmp/gjzwzh_w40
R=$PWD/reports/w40
cleanup(){
 if [ -n "${SERVERPID:-}" ]; then
  kill -TERM "$SERVERPID" 2>/dev/null || :
  wait "$SERVERPID" || :
  sleep 5
 fi
 if [ -n "${mon:-}" ]; then kill "$mon" || :; fi
 python - <<'PY'
import shutil,pathlib
p=pathlib.Path('/tmp/gjzwzh_w40')
assert p.resolve()==p
shutil.rmtree(p)
PY
 nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv
 echo FINISHED
}
trap cleanup EXIT
sha256sum -c "$R/files.sha"
echo "a21275916f4823fe74d6b738c700cc2435409513bb5e277c285959d6f8bf9285  $D/dev.tgz" | sha256sum -c -
tar xzf "$D/dev.tgz" -C "$D"
cp -r reports/w33/runner "$D/"
cp -r runtime/. "$D/runner/"
sed -i 's@reports/w33/@reports/w40/@g' "$D/runner/serving/launch_vllm.py"
cd "$R"
cp ../w36/launch.sh .
sed s/gjzwzh_w36/gjzwzh_w40/g ../w36/run.sh >run.sh
sed s/gjzwzh_w36/gjzwzh_w40/g ../w36/summary.py >summary.py
nvidia-smi -i 0 --query-compute-apps=timestamp,pid,used_memory --format=csv,noheader,nounits -lms 200 >process.csv &
mon=$!
bash launch.sh >server.log 2>&1 &
export SERVERPID=$!
echo "$SERVERPID" >pid
eval_seed(){
 mkdir "$1" "$D/dev28"
 ln -s "$PWD/server.log" "$D/dev28/dev_v41_vllm_server.log"
 bash run.sh "$2" 1 >"$1/run.log" 2>&1
 (cd "$1"; python ../summary.py)
 mv "$D/dev28" "$1/"
}
eval_seed all 6101
python - <<'PY' > flags.sh
from collections import Counter
import json
rows=map(json.loads,open('all/dev28/dev_v41_details.jsonl'))
good=Counter(r['kind'] for r in rows if r['final_grade']=='correct')
for subject,base,flag in zip('arc picture poem riddle math code cast'.split(),[27,46,52,30,36,48,32],'ARC_STAGGER PIC_LEN_CHECK POEM_REV_ANCHOR RIDDLE_COT MATH_CALC_RETRY CODE_DOCTEST CAST_PAIRWISE'.split()):
 print('export V9_'+flag+'='+str(int(good[subject]>base)))
print('score='+str(json.load(open('all/dev_v41_summary.json'))['final_points']))
PY
cat flags.sh
source flags.sh
if grep -q '=1$' flags.sh && grep -q '=0$' flags.sh; then eval_seed selected 6101; fi
if python -c "import sys;sys.exit(not ($score > 111.07))"; then eval_seed confirm 6102; fi
echo SUCCESS
