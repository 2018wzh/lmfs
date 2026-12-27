#!/usr/bin/env bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v8
exec 8>status/w6.lock
flock -n 8
mkdir -p loras
z=base_mb_adapter/mb_adapter_bf16.safetensors.zst
while [[ ! -s status/merge.json ]]; do
 if [[ $(stat -c%s "$z" 2>/dev/null || true) == 379980414 ]]; then
  echo "67fbe10bc8f6b46d5913e556adee7e5d9b20e6eed23a1034cb19fda8c6640c0e  $z" | sha256sum -c -
  if ! bash scripts/merge_mb_on_l40.sh; then
   flock status/merge.lock true
   test -s status/merge.json
  fi
  break
 fi
 sleep 10
done
python3 -c 'import json; d=json.load(open("status/merge.json")); assert d["scale"]==.8 and d["residual"]==0 and len(d["argmax"])==3 and d["dtype"]=="bf16"'
sha256sum base_mb/*.safetensors >status/w6sha
while [[ ! -s status/w6bench.done ]]; do sleep 3; done
export PYTHONPATH=$PWD/../lmfs-v5/training_lib:$PWD/../lmfs-v5/deps:$PWD/../lmfs-v5 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
../lmfs-v5/trainer/bin/python -Bu scripts/w6_sft.py build
function queue_wave {
 export CUDA_VISIBLE_DEVICES=$1
 shift
 for kind in "$@"; do
  test ! -e "loras/$kind"
  test "$(du -sb . | cut -f1)" -lt 90000000000
  until [[ $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 300 ]]; do sleep 5; done
  ../lmfs-v5/trainer/bin/python -Bu scripts/w6_sft.py "$kind" >"status/w6-$kind.log" 2>&1 &
  pid=$!
  echo "$pid $(date +%s)" >"status/w6-$kind.pid"
  wait "$pid"
  test -s "loras/$kind/checkpoint/adapter_model.safetensors"
  date -Is >"status/w6-$kind.done"
 done
}
queue_wave 0 arc riddle &
q0=$!
queue_wave 1 picture object &
q1=$!
wait "$q0"
wait "$q1"
