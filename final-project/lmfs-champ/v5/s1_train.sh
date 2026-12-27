#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
export PYTHONPATH="$PWD/training_lib:$PWD/deps:$PWD" CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
exec 9>s1.lock
flock -n 9 || exit 1
phase=preflight
trap 'echo "S1 $phase exit=$? $(date -Is)"' EXIT
test ! -e full1
echo '98b86a1087f708aac2285fd0f4d7ca2c0c3711a1c9979ee44bf614b60ac7138a  s1.tgz'|sha256sum -c -
tar xzf s1.tgz
echo 'fdd25d2bbd96da0e63737b289740716697a864e7f5f81bd2b6e8e8364c1c2a17  s1/train.jsonl'|sha256sum -c -
sed "s/base=Path('data')/base=Path('s1')/" check_data.py >s1/check_s1.py
CUDA_VISIBLE_DEVICES='' trainer/bin/python -u s1/check_s1.py train.jsonl >s1_pre.log 2>&1
tail -1 s1_pre.log
python3 -c 'import json;d=json.loads(open("s1_pre.log").read().splitlines()[-1]);assert d["n"]==5408 and len(d["kind"])==8 and d["max_length"]<=8192'
phase=train
nvidia-smi -i 0,1 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{print;if ($1 !~ /L40/ || $2+0>40 || $3+0!=0) bad=1}END{if(bad||NR!=2) exit 1}'
echo "training $(date -Is)"
trainer/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 train/train_lora.py --model "$PWD/base" --data s1/train.jsonl --out full1 --epochs 2 --lr 8e-5 --grad-accum 8 --save-steps 169 --save-total-limit 1 --task-weights '{"poem":1.5}' >s1_train.log 2>&1
python3 -c 'import json;d=json.load(open("full1/report.json"));assert d["step"]==676 and d["epoch"]==2 and len(set(r["after"] for r in d["records"]))==1'
export CUDA_VISIBLE_DEVICES=0
for epoch in 2 1;do
 phase=merge$epoch
 p=full1/e$epoch
 mkdir "$p"
 echo "$phase $(date -Is)"
 trainer/bin/python -u train/merge_lora.py --base "$PWD/base" --adapter "full1/checkpoint-epoch-00000$epoch" --out "$p/merged" --report "$p/merge.json" --scale 0.8 >"$p/merge.log" 2>&1
 python3 -c 'import json,sys; j=json.load(open(sys.argv[1])); assert not j["residual_lora"] and j["comparison"]["argmax_rate"]==1' "$p/merge.json"
 phase=eval$epoch
 echo "$phase $(date -Is)"
 PYTHONPATH="$PWD" ../lmfs-champ-v3/.venv-vllm/bin/python eval/eval_dev.py --model "$PWD/$p/merged" --split dev --max-model-len 8192 --concurrency 4 --port 18574 --use-w7c-guards --enable-arc-cpu-solver --out "$p/dev28" >"$p/eval.log" 2>&1
done
phase=done
