#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/training_lib:$PWD/deps:$PWD"
exec 9>pipeline.lock
flock -n 9 || exit 1
phase=preflight
trap 'echo "$phase exit=$? at $(date -Is)"' EXIT
test ! -e pilot
echo "d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301  data/train.jsonl" | sha256sum -c -
CUDA_VISIBLE_DEVICES='' trainer/bin/python -u check_data.py train.jsonl >preflight.log 2>&1
tail -1 preflight.log
phase=weights
for i in $(seq 1 180); do
 if [ -f base/model.safetensors-00001-of-00002.safetensors ] && [ -f base/model.safetensors-00002-of-00002.safetensors ]; then break; fi
 sleep 15
done
(cd base; sha256sum -c ../base.sha256)
phase=ddp
nvidia-smi -i 0,1 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{print;if ($1 !~ /L40/ || $2+0>40 || $3+0!=0) bad=1}END{if(bad||NR!=2) exit 1}'
export CUDA_VISIBLE_DEVICES=0,1
echo "training $(date -Is)"
trainer/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 train/train_lora.py --model "$PWD/base" --data data/train.jsonl --out pilot --epochs 1 --lr 8e-5 --grad-accum 8 --save-steps 66 --save-total-limit 1 >train.log 2>&1
phase=merge
export CUDA_VISIBLE_DEVICES=0
trainer/bin/python -u train/merge_lora.py --base "$PWD/base" --adapter pilot/checkpoint-epoch-000001 --out pilot/merged --report pilot/merge.json --scale 0.8 >merge.log 2>&1
python3 -c 'import json; j=json.load(open("pilot/merge.json")); assert not j["residual_lora"] and j["comparison"]["argmax_rate"]==1'
phase=eval
export PYTHONPATH="$PWD"
../lmfs-champ-v3/.venv-vllm/bin/python eval/eval_dev.py --model "$PWD/pilot/merged" --split dev --max-model-len 8192 --concurrency 4 --port 18574 --use-w7c-guards --enable-arc-cpu-solver --out pilot/dev28 >eval.log 2>&1
phase=done
