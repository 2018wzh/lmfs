#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
export PYTHONPATH="$PWD/training_lib:$PWD/deps:$PWD" CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
exec 9>s2.lock
flock -n 9
phase=check
trap 'echo "S2 $phase exit=$? $(date -Is)"' EXIT
test ! -e full2
test ! -e slot1
echo "$1  s2.tgz" | sha256sum -c -
tar xzf s2.tgz
mkdir slot1
cp -r train serving eval slot1/
for d in contracts harness benchmark practice;do ln -s ../$d slot1/$d;done
python3 - <<'PY'
from pathlib import Path
import hashlib,json
p=Path('slot1/train/merge_lora.py')
s=p.read_text()
assert s.count("get('CUDA_VISIBLE_DEVICES')!='0'")==1
idx="base_keys=set(json.loads((Path(base)/'model.safetensors.index.json').read_text())['weight_map'])"
assert s.count(idx)==1
s=s.replace(idx,"from safetensors import safe_open\n    with safe_open(str(Path(base)/'model.safetensors'),framework='pt') as handle: base_keys=set(handle.keys())")
p.write_text(s.replace("get('CUDA_VISIBLE_DEVICES')!='0'","get('CUDA_VISIBLE_DEVICES')!='1'").replace('GPU 0','GPU 1'))
p=Path('slot1/serving/launch_vllm.py')
s=p.read_text()
assert 'os.environ.get("CUDA_VISIBLE_DEVICES") != "0"' in s
p.write_text(s.replace('"-i","0"','"-i","1"').replace('os.environ.get("CUDA_VISIBLE_DEVICES") != "0"','os.environ.get("CUDA_VISIBLE_DEVICES") != "1"').replace('GPU 0','GPU 1'))
d=json.load(open('s2/manifest.json'))['train']
assert hashlib.sha256(open('s2/train.jsonl','rb').read()).hexdigest()==d['sha256'] and len(d['kinds'])==8
assert json.load(open("pilot/merge.json"))["merged"]["files"]["model.safetensors"]=="023ccf4119f459dd2a2bf0f5736832cf0ef9c0819d82a8112c4133d153af6086"
PY
sed "s/base=Path('data')/base=Path('s2')/" check_data.py >s2/pre.py
CUDA_VISIBLE_DEVICES='' trainer/bin/python -u s2/pre.py train.jsonl >s2_pre.log 2>&1
tail -1 s2_pre.log
nvidia-smi -i 1 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{print;if ($1 !~ /L40/ || $2+0>40 || $3+0!=0) bad=1}END{if(bad||NR!=1) exit 1}'
phase=train
echo "$phase $(date -Is)"
trainer/bin/python -u train/train_lora.py --model "$PWD/pilot/merged" --data s2/train.jsonl --out full2 --epochs 1 --lr 4e-5 --grad-accum 8 --save-steps 165 --save-total-limit 1 --task-weights '{"poem":1.5}' >s2_train.log 2>&1
phase=merge
echo "$phase $(date -Is)"
trainer/bin/python -u slot1/train/merge_lora.py --base "$PWD/pilot/merged" --adapter full2/checkpoint-epoch-000001 --out full2/merged --report full2/merge.json --scale 0.8 >full2/merge.log 2>&1
python3 -c 'import json; j=json.load(open("full2/merge.json")); assert not j["residual_lora"] and j["comparison"]["argmax_rate"]==1'
phase=eval
echo "$phase $(date -Is)"
PYTHONPATH="$PWD/slot1" ../lmfs-champ-v3/.venv-vllm/bin/python slot1/eval/eval_dev.py --model "$PWD/full2/merged" --split dev --max-model-len 8192 --concurrency 4 --port 18576 --use-w7c-guards --enable-arc-cpu-solver --out full2/dev28 >full2/eval.log 2>&1
python3 compare.py pilot full2 >full2/compare.json
phase=done
