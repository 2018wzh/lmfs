#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
export PYTHONPATH="$PWD/training_lib:$PWD/deps:$PWD" CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
exec 9>expert.lock
flock -n 9 || exit 1
trap 'echo "expert stage exit=$? $(date -Is)"' EXIT
python3 experts.py
for k in math arc control; do
 CUDA_VISIBLE_DEVICES='' trainer/bin/python check_data.py "${k}_v5.jsonl" >"${k}_preflight.log" 2>&1
 tail -1 "${k}_preflight.log"
done
echo "All expert inputs validated at $(date -Is)"
for i in $(seq 1 300);do
 if grep -qE '^(ddp|merge) exit=[1-9]' "${PARENT_LOG:-pipeline.log}";then exit 1;fi
 if [ -f pilot/merge.json ];then break;fi
 sleep 10
done
python3 -c 'import json; j=json.load(open("pilot/merge.json")); assert not j["residual_lora"] and j["comparison"]["argmax_rate"]==1'
for k in math arc control;do
 test ! -e "pilot/$k"
 nvidia-smi -i 1 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{print;if ($1 !~ /L40/ || $2+0>40 || $3+0!=0) bad=1}END{if(bad||NR!=1) exit 1}'
 echo "starting $k $(date -Is)"
 trainer/bin/python -u -c 'from train import train_lora as tr; tr.spec.LANGUAGE_LORA_R=64; tr.spec.LANGUAGE_LORA_ALPHA=128; tr.main()' --model "$PWD/pilot/merged" --data "data/${k}_v5.jsonl" --out "pilot/$k" --epochs 1 --lr 2e-5 --grad-accum 8 --save-steps 150 --save-total-limit 1 >"$k.log" 2>&1
 sleep 4
done
trainer/bin/python -u probe.py >probe.log 2>&1
