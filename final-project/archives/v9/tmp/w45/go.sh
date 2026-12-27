set -euo pipefail
cd /ai/lmfs2026/gjzwzh/v8
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID V9_DEFAULT=1 PYTHONDONTWRITEBYTECODE=1
source ./activate_v8.sh
D=/tmp/gjzwzh_w45
R=$PWD/reports/w45
cleanup(){
 if [ -n "${SERVERPID:-}" ]; then
  kill -TERM "$SERVERPID" 2>/dev/null || :
  wait "$SERVERPID" || :
  sleep 5
 fi
 if [ -n "${mon:-}" ]; then kill "$mon" || :; fi
 python - <<'PY'
import shutil,pathlib
p=pathlib.Path('/tmp/gjzwzh_w45')
assert p.resolve()==p
shutil.rmtree(p)
PY
 nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv
 echo FINISHED
}
trap cleanup EXIT
source "$R/selected.env"
python -c 'import importlib.metadata as m;assert m.version("vllm")=="0.35.0"'
mv runtime "$R/runtime_before"
cp -r "$R/runtime" .
sha256sum -c "$R/files.sha"
echo "9c992c8286fb29b179138bc6c73ed2166c9aba273957d55bc5d74b0862d8ad82  $D/dev.tgz" | sha256sum -c -
tar xzf "$D/dev.tgz" -C "$D"
cp -r reports/w33/runner "$D/"
cp -r runtime/. "$D/runner/"
sed -i 's@reports/w33/@reports/w45/@g' "$D/runner/serving/launch_vllm.py"
cd "$R"
cp ../w36/launch.sh .
sed s/gjzwzh_w36/gjzwzh_w45/g ../w36/run.sh >run.sh
sed s/gjzwzh_w36/gjzwzh_w45/g ../w36/summary.py >summary.py
nvidia-smi -i 0 --query-compute-apps=timestamp,pid,used_memory --format=csv,noheader,nounits -lms 200 >process.csv &
mon=$!
bash launch.sh >server.log 2>&1 &
export SERVERPID=$!
echo "$SERVERPID" >pid
eval_seed(){
 date "+%F %T.%3N" >>times
 mkdir "$1" "$D/dev28"
 ln -s "$PWD/server.log" "$D/dev28/dev_v41_vllm_server.log"
 bash run.sh "$2" 1 >"$1/run.log" 2>&1
 (cd "$1"; python ../summary.py)
 mv "$D/dev28" "$1/"
}
eval_seed s6101 6101
eval_seed s6102 6102
date "+%F %T.%3N" >>times
echo SUCCESS
