#!/bin/sh
set -eu
cd /ai/lmfs2026/wzhgjz/final-retest
export CUDA_VISIBLE_DEVICES=3
export LMFS_BASE_MODELS="$PWD/base-models"
export BS=8
for model in Qwen3.5-4B-Base gemma-3-4b-pt; do
    while ! test -e "$LMFS_BASE_MODELS/$model/.download-complete" || ! .venv/bin/python -c 'import transformers,torch,accelerate; assert torch.cuda.is_available()' >/dev/null 2>&1; do
        sleep 15
    done
    while [ "$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -gt 1024 ]; do
        echo "GPU 3 is occupied; waiting"
        sleep 30
    done
    .venv/bin/python -u gpu_unified.py "$model" >"$model-unified.log" 2>&1
    .venv/bin/python -u gpu_unified.py "$model" --single >"$model-unified-single.log" 2>&1
done
