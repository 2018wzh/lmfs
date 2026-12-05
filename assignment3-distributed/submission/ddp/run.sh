#!/usr/bin/env bash
set -e

source /env/a3/bin/activate

export CUDA_VISIBLE_DEVICES=2,3

torchrun --standalone --nproc-per-node=2 --max-restarts=0 train.py \
    --data /mnt/mnt/zjdx/data/wzhgjz/owt \
    --run "/mnt/mnt/zjdx/data/wzhgjz/runs/ddp-formal-$(date +%Y%m%d-%H%M%S)" \
    --project lmfs-assignment3
