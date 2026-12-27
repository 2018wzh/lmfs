#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
export PYTHONPATH="$PWD/training_lib:$PWD/deps:$PWD" CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
exec 9>a3.lock
flock -n 9 || exit 1
test ! -e arc_only
phase=preflight
trap 'echo "A3 $phase exit=$? $(date -Is)"' EXIT
echo '84b4637b794f8ace86a44d2cf2436bbfb6c1cd7d5f7987f703e4eac7b92299c7  only_arc.jsonl'|sha256sum -c -
echo '77ee553cc8cd90a80e9dab15042cec255251ddc433f7488a0a44743eb58475e6  full2/checkpoint-epoch-000001/adapter_model.safetensors' |sha256sum -c -
python3 - <<'PY'
from pathlib import Path
import shutil,json
p=Path('a3');p.mkdir(exist_ok=True)
shutil.copyfile('only_arc.jsonl',p/'train.jsonl')
rows=[json.loads(l) for l in open('only_arc.jsonl')]
assert len(rows)==376 and all(r['meta']['split']=='train' for r in rows)
control=list(map(json.loads,open('control60/train.jsonl')))
assert len(control)==len(rows) and all(a['prefix']==b['prefix'] for a,b in zip(rows,control))
assert len([1 for a,b in zip(rows,control) if a!=b])==48 and all(a['kind']=='arc' for a,b in zip(rows,control) if a!=b)
for r in rows:
 f=r['image']
 if not f:continue
 src=Path('control60')/f
 dest=p/f
 assert dest.resolve().is_relative_to(p.resolve())
 dest.parent.mkdir(parents=True,exist_ok=True)
 shutil.copyfile(src,dest)
PY
sed "s/base=Path('data')/base=Path('a3')/" check_data.py >a3/pre.py
CUDA_VISIBLE_DEVICES='' trainer/bin/python -u a3/pre.py train.jsonl >a3_pre.log 2>&1
tail -1 a3_pre.log
nvidia-smi -i 1 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{print;if ($1 !~ /L40/ || $2+0>40 || $3+0!=0) bad=1}END{if(bad||NR!=1) exit 1}'
phase=train
echo "$phase $(date -Is)"
trainer/bin/python -u train/train_lora.py --model "$PWD/pilot/merged" --init-adapter-from "$PWD/full2/checkpoint-epoch-000001" --data a3/train.jsonl --out arc_only --epochs 1 --lr 1.5e-5 --grad-accum 8 --task-weights '{"poem":1.5}' >a3_train.log 2>&1
phase=merge
echo "$phase $(date -Is)"
trainer/bin/python -u slot1/train/merge_lora.py --base "$PWD/pilot/merged" --adapter arc_only/checkpoint-epoch-000001 --out arc_only/merged --report arc_only/merge.json --scale 0.8 >arc_only/merge.log 2>&1
python3 -c 'import json; j=json.load(open("arc_only/merge.json")); assert not j["residual_lora"] and j["comparison"]["argmax_rate"]==1'
phase=eval
echo "$phase $(date -Is)"
PYTHONPATH="$PWD/slot1" ../lmfs-champ-v3/.venv-vllm/bin/python slot1/eval/eval_dev.py --model "$PWD/arc_only/merged" --split dev --max-model-len 8192 --concurrency 4 --port 18576 --use-w7c-guards --enable-arc-cpu-solver --out arc_only/dev28 >arc_only/eval.log 2>&1
python3 compare.py full2 arc_only >arc_only/vs_s2.json
python3 compare.py pilot arc_only >arc_only/vs_s0.json
python3 compare.py full3_control arc_only >arc_only/vs_control.json
python3 compare.py full3 arc_only >arc_only/vs_full.json
phase=done
