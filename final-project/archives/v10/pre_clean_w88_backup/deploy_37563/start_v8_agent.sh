#!/usr/bin/env bash
set -euo pipefail
cd /ai/lmfs2026/gjzwzh/v8
source ./activate_v8.sh
export V8_ARENA_P0=1
export V8_DEFAULT=1 V8_LORA_ROUTE=1 V8_LORA_MAP='{"picture":"pic3","riddle":"pic3","cast":"cast-v8"}' V8_CAST_STITCH_MEAN=1 V8_CAST_CLAHE=0 V8_OBJECT_COMP=1 V8_OBJECT_ADAPTIVE=1 V6_POEM_TOKENIZER="$PWD/base_mb" V74_NUMERIC=1 V74_OBJECTS=1 V78_EVIDENCE=1 V76_CASES=1 V74_MINIMUM=1 V82_ON=1 V82_VIEW=1 V82_TEXT=1 V82_WIDE=1 V82_PICK=1 V82_LONG=1
cd runtime
exec python connect_agent.py --judge-ip "${JUDGE_IP:-172.23.166.133}" --judge-port "${JUDGE_PORT:-8080}" --model-url "http://127.0.0.1:${V8_PORT:-28635}/v1/" --model "$(realpath -s ../base_mb)" --wait
