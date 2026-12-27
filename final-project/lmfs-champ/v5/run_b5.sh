#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
export PYTHONPATH="$PWD/training_lib:$PWD/deps:$PWD" CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
exec 9>b5.lock
flock -n 9
phase=preflight
trap 'echo "B5 $phase exit=$? $(date -Is)"' EXIT
test ! -e b5_run
echo '0300ae6257072c197fbaffd75a9558f478451aa3062713e72c13be22bcecf211  b5.tgz'|sha256sum -c -
tar xzf b5.tgz
echo '9bed8ab86c8a0765d996c265aebc13f391a43d67380d31410c8ab6b883e50928  b5/train.jsonl'|sha256sum -c -
echo '8514fea3ab7f21f9c124f0486bed7f03780572c152e74f4a4b9d3b8b17629650  arc_only/checkpoint-epoch-000001/adapter_model.safetensors'|sha256sum -c -
sed "s/base=Path('data')/base=Path('b5')/" check_data.py >b5/pre.py
CUDA_VISIBLE_DEVICES='' trainer/bin/python -u b5/pre.py train.jsonl >b5_pre.log 2>&1
tail -1 b5_pre.log
phase=wait
for i in $(seq 1 160);do
 if grep -q '^merge2 ' b4.log;then break;fi
 if grep -q 'exit=[1-9]' b4.log;then exit 1;fi
 sleep 25
done
grep -q '^merge2 ' b4.log
nvidia-smi -i 1 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{print;if ($1 !~ /L40/ || $2+0>40 || $3+0!=0) bad=1}END{if(bad||NR!=1) exit 1}'
phase=train
echo "$phase $(date -Is)"
trainer/bin/python -u train/train_lora.py --model "$PWD/pilot/merged" --init-adapter-from "$PWD/arc_only/checkpoint-epoch-000001" --data b5/train.jsonl --out b5_run --epochs 1 --lr 1.5e-5 --grad-accum 8 --save-steps 104 --save-total-limit 1 --task-weights '{"poem":1.5}' >b5_train.log 2>&1
phase=merge
echo "$phase $(date -Is)"
trainer/bin/python -u slot1/train/merge_lora.py --base "$PWD/pilot/merged" --adapter b5_run/checkpoint-epoch-000001 --out b5_run/merged --report b5_run/merge.json --scale 0.8 >b5_run/merge.log 2>&1
python3 -c 'import json; j=json.load(open("b5_run/merge.json")); assert not j["residual_lora"] and j["comparison"]["argmax_rate"]==1'
phase=eval
echo "$phase $(date -Is)"
PYTHONPATH="$PWD/slot1" ../lmfs-champ-v3/.venv-vllm/bin/python slot1/eval/eval_dev.py --model "$PWD/b5_run/merged" --split dev --max-model-len 8192 --concurrency 4 --port 18576 --use-w7c-guards --enable-arc-cpu-solver --out b5_run/dev28 >b5_run/eval.log 2>&1
python3 compare.py arc_only b5_run >b5_run/vs_a3.json
phase=done
