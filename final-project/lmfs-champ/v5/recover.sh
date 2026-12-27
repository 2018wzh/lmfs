#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
exec 8>pipeline.lock
flock -n 8
test ! -e pilot/merged && test ! -e pilot/merge.json || exit 1
source <(grep '^export ' pipeline.sh | head -2)
export CUDA_VISIBLE_DEVICES=0
phase=merge
trap 'echo "$phase exit=$? $(date -Is)"' EXIT
python3 - <<'PY'
import json
r=json.load(open('pilot/report.json'))
assert r['step']==131 and r['epoch']==1 and {i['after'] for i in r['records']}=={'8467abb2fb3978ea31809e4ec165383b02b4829b225e589deda15910525851d5'}
assert r['dataset_hash']=='78ca8cdd2b1362c26cfc37a5ec105c4a4b237e8d9c11be57dca021583d216b48'
PY
sha256sum pilot/checkpoint{,-epoch-000001}/adapter_model.safetensors | tee recovery.sha
test "$(cut -d ' ' -f1 recovery.sha|sort -u|wc -l)" = 1
nvidia-smi -i 0 --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '{print;if ($1 !~ /L40/ || $2+0>40 || $3+0!=0) bad=1}END{if(bad||NR!=1) exit 1}'
trainer/bin/python -u train/merge_lora.py --base "$PWD/base" --adapter pilot/checkpoint-epoch-000001 --out pilot/merged --report pilot/merge.json --scale 0.8 >merge2.log 2>&1
python3 -c 'import json; j=json.load(open("pilot/merge.json")); assert not j["residual_lora"] and j["comparison"]["argmax_rate"]==1'
phase=eval
PARENT_LOG=recovery.log nohup bash expert_stage.sh 8>&- >expert2.log 2>&1 </dev/null &
echo "experts pid $!"
export PYTHONPATH="$PWD"
../lmfs-champ-v3/.venv-vllm/bin/python eval/eval_dev.py --model "$PWD/pilot/merged" --split dev --max-model-len 8192 --concurrency 4 --port 18574 --use-w7c-guards --enable-arc-cpu-solver --out pilot/dev28 >eval.log 2>&1
phase=done
