set -euo pipefail
export PYTHONPATH="$PWD/training_lib:$PWD/deps:$PWD" CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
phase=eval2
trap 'echo "B4 $phase exit=$? $(date -Is)"' EXIT
p=b4_run/e2
 PYTHONPATH="$PWD" ../lmfs-champ-v3/.venv-vllm/bin/python eval/eval_dev.py --model "$PWD/$p/merged" --split dev --max-model-len 8192 --concurrency 4 --port 18574 --use-w7c-guards --enable-arc-cpu-solver --out "$p/dev28" >"$p/eval.log" 2>&1
for epoch in 1;do
 phase=merge$epoch
 p=b4_run/e$epoch
 mkdir "$p"
 echo "$phase $(date -Is)"
 trainer/bin/python -u train/merge_control.py --base "$PWD/pilot/merged" --adapter "b4_run/checkpoint-epoch-00000$epoch" --out "$p/merged" --report "$p/merge.json" --scale 0.8 >"$p/merge.log" 2>&1
 python3 -c 'import json,sys; j=json.load(open(sys.argv[1])); assert not j["residual_lora"] and j["comparison"]["argmax_rate"]==1' "$p/merge.json"
 phase=eval$epoch
 echo "$phase $(date -Is)"
 PYTHONPATH="$PWD" ../lmfs-champ-v3/.venv-vllm/bin/python eval/eval_dev.py --model "$PWD/$p/merged" --split dev --max-model-len 8192 --concurrency 4 --port 18574 --use-w7c-guards --enable-arc-cpu-solver --out "$p/dev28" >"$p/eval.log" 2>&1
done
phase=done
