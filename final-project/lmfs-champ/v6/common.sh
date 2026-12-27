#!/bin/bash
set -euo pipefail
V=/sata/public/zhw/lmfs-v5
W=/sata/public/zhw/lmfs-v6
cd "$W"
gpu=$1
tag=$2
case "$gpu" in
0) uuid=GPU-7680f438-f96d-00f7-766d-b0787597d204; root="$V"; port=18660;;
1) uuid=GPU-7ea835ed-bf5d-b1d1-ec4d-04d44effb0a2; root="$V/slot1"; port=18661;;
*) exit 8;;
esac
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]]
exec 8>"$W/gpu-$gpu.lock"
flock -n 8 || exit 75
D="$W/$tag"
mkdir "$D"
phase=initial
trap 'rc=$?; printf "%s %s %s\n" "$phase" "$rc" "$(date -Is)" > "$D/exit"; echo "EXIT $tag $phase $rc $(date -Is)"' EXIT
echo $$ > "$D/pid"
export TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
[ "$(date +%s)" -lt "$(date -d '2026-12-25 22:00' +%s)" ]
check_slot(){
 nvidia-smi -i "$gpu" --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v u="$uuid" '{print;if($1!="NVIDIA L40"||$2!=u||$3+0>40||$4+0!=0)bad=1} END{if(bad||NR!=1)exit 1}'
}
guard(){
 for round in {1..12};do
  if check_slot;then return 0;fi
  sleep 3
 done
 return 1
}
guard
echo "$tag device=$gpu $(date -Is)"
test "$(df -B1 --output=avail "$W" | tail -1)" -gt 42949672960
PY=/sata/public/zhw/lmfs-champ-v3/.venv-vllm/bin/python
function eval_dev(){
  local model=$1 dst=$2
  phase=evaluate
  cd "$V"
  guard
  echo "$phase $tag $(date -Is)"
  PYTHONPATH="$root" "$PY" "$root/eval/eval_dev.py" --model "$model" --split dev --max-model-len 8192 --concurrency 4 --port "$port" --use-w7c-guards --enable-arc-cpu-solver --out "$dst/dev28" > "$dst/eval.log" 2>&1
  python3 -B compare.py b4_run/e2 "$dst" > "$dst/vs_b4.json"
  python3 -B -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["candidate"],p["by_kind"])' "$dst/vs_b4.json"
}
