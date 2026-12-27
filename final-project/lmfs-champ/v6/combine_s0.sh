#!/bin/bash
set -euo pipefail
W=/sata/public/zhw/lmfs-v6
V=/sata/public/zhw/lmfs-v5
cd "$W"
test ! -e ap35
export PYTHONPATH="$V/training_lib:$V/deps:$V" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
"$V/trainer/bin/python" -B combine.py p0/model_run/checkpoint-epoch-000001 "$V/arc_only/checkpoint-epoch-000001" ap35 0.35 6a0700b680e2bb6d7978eff0c30fe471e141df3cad4076c41890db230d262dd1 8514fea3ab7f21f9c124f0486bed7f03780572c152e74f4a4b9d3b8b17629650
echo "done"
