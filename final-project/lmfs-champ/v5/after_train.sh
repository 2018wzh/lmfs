#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
exec 9>distill.lock
flock -n 9 || exit 1
export PYTHONPATH="$PWD/training_lib:$PWD/deps:$PWD" CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
trap 'echo "distill exit=$? $(date -Is)"' EXIT
test ! -e pilot/d0
for i in $(seq 1 260);do
 if grep -q 'exit=[1-9]' s1.log;then exit 1;fi
 if grep -q '^merge2 ' s1.log; then break; fi
 sleep 30
done
grep -q '^merge2 ' s1.log
python3 -c 'import json; r=json.load(open("full1/report.json")); assert r["epoch"]==2 and r["step"]==676'
nvidia-smi -i 1 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{print; if($1 !~ /L40/ || $2+0>40 || $3+0!=0)bad=1} END{if(bad||NR!=1)exit 1}'
trainer/bin/python -u distill.py d0
