#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v6
test "$1" = 0; test "$2" = p305_route
for j in {1..1560};do
 if [ -e p2_same_policy06/exit ];then break;fi
 sleep 10
done
grep -q '^done 0 ' p2_same_policy06/exit
source "$PWD/common.sh"
cd "$W/policy06/slot0"
export V6_VERSE_MODE=anchor V6_MATH_SINGLE=guard V6_POEM_WIDTH=3 V6_POEM_REVERSE=1 V6_BALANCED_CAST=1 V6_ARC_RULES=2 V6_CODE_TESTS=1
phase=route
guard
PYTHONPATH="$PWD" "$PY" -B "$W/route_public.py" --model "$V/pilot/merged" --split dev --max-model-len 8192 --concurrency 4 --port "$port" --use-w7c-guards --enable-arc-cpu-solver --out "$D/dev28" > "$D/eval.log" 2>&1
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" "$PY" -B measure.py "$D" > "$D/metrics.json"
cd "$V"
python3 -B compare.py b4_run/e2 "$D" > "$D/vs_b4.json"
cat "$D/metrics.json"
phase=done
