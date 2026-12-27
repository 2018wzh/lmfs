#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
export PYTHONPATH="$PWD/training_lib:$PWD/deps:$PWD" CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
exec 9>control60.lock
flock -n 9
phase=check
trap 'echo "C3 $phase exit=$? $(date -Is)"' EXIT
test ! -e full3_control
echo 'dd43eacd555214bfbac66085cb410b8a8c742b3fcff48157578258b80ae23420  control60.tgz' | sha256sum -c -
tar xzf control60.tgz
echo 'f88faa6270d721d6beb4c1caf3b9c76bc7296aee49c4ec961eb06335dab1c1ae  control60/train.jsonl'|sha256sum -c -
echo '77ee553cc8cd90a80e9dab15042cec255251ddc433f7488a0a44743eb58475e6  full2/checkpoint-epoch-000001/adapter_model.safetensors'|sha256sum -c -
python3 - <<'PY'
import json
a,b=[list(map(json.loads,open(k+'/train.jsonl'))) for k in ('s3','control60')]
assert len(a)==len(b)==376 and [x['prefix'] for x in a]==[x['prefix'] for x in b]
assert sum(x==y for x,y in zip(a,b))==282
assert not any(x['meta'].get('origin_id','').startswith('lm5_') for x in b)
PY
sed "s/base=Path('data')/base=Path('control60')/" check_data.py >control60/pre.py
CUDA_VISIBLE_DEVICES='' trainer/bin/python -u control60/pre.py train.jsonl >c3_pre.log 2>&1
tail -1 c3_pre.log
for i in $(seq 1 120);do
 if grep -q '^cleanup' s2_live.log;then break;fi
 sleep 15
done
grep -q '^cleanup' s2_live.log
sleep 4
nvidia-smi -i 0 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{print;if ($1 !~ /L40/ || $2+0>40 || $3+0!=0) bad=1}END{if(bad||NR!=1) exit 1}'
phase=train
echo "$phase $(date -Is)"
trainer/bin/python -u train/train_lora.py --model "$PWD/pilot/merged" --init-adapter-from "$PWD/full2/checkpoint-epoch-000001" --data control60/train.jsonl --out full3_control --epochs 1 --lr 1.5e-5 --grad-accum 8 --task-weights '{"poem":1.5}' >c3_train.log 2>&1
phase=merge
echo "$phase $(date -Is)"
sed "s/get('CUDA_VISIBLE_DEVICES')!='1'/get('CUDA_VISIBLE_DEVICES')!='0'/;s/L40 GPU 1/L40 GPU 0/" slot1/train/merge_lora.py >train/merge_control.py
trainer/bin/python -u train/merge_control.py --base "$PWD/pilot/merged" --adapter full3_control/checkpoint-epoch-000001 --out full3_control/merged --report full3_control/merge.json --scale 0.8 >full3_control/merge.log 2>&1
python3 -c 'import json; j=json.load(open("full3_control/merge.json")); assert not j["residual_lora"] and j["comparison"]["argmax_rate"]==1'
phase=eval
echo "$phase $(date -Is)"
PYTHONPATH="$PWD" ../lmfs-champ-v3/.venv-vllm/bin/python eval/eval_dev.py --model "$PWD/full3_control/merged" --split dev --max-model-len 8192 --concurrency 4 --port 18574 --use-w7c-guards --enable-arc-cpu-solver --out full3_control/dev28 >full3_control/eval.log 2>&1
python3 compare.py full2 full3_control >full3_control/vs_s2.json
if [ -s full3/dev28/dev_v41_summary.json ];then python3 compare.py full3_control full3 >full3_control/teammate_delta.json;fi
phase=done
