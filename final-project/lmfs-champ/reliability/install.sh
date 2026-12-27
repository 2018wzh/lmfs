#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=../champion_v3_gen2
for dir in contracts harness serving; do
  mkdir -p "$dir"
  cp "$src/$dir/"*.py "$dir/"
done
cp "$src/serving/raw_image_template.jinja" serving/
cp ../lmfs-champ-w9/contracts/split_manifest.json contracts/
patch --batch --fuzz=0 -p0 < agent.patch
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
../.venv-vllm/bin/python -B -m unittest -v test_reliability
