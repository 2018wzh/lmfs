#!/usr/bin/env bash
set -euo pipefail
cd /ai/lmfs2026/gjzwzh/v8
source ./activate_v8.sh
export V8_ARENA_P0=1
export V8_DEFAULT=1 V8_LORA_ROUTE=1 V8_LORA_MAP='{"picture":"pic3","riddle":"pic3","cast":"cast-v8"}' V8_CAST_STITCH_MEAN=1 V8_CAST_CLAHE=0 V8_OBJECT_COMP=1 V8_OBJECT_ADAPTIVE=1 V6_POEM_TOKENIZER="$PWD/base_mb" V74_NUMERIC=1 V74_OBJECTS=1 V78_EVIDENCE=1 V76_CASES=1 V74_MINIMUM=1 V82_ON=1 V82_VIEW=1 V82_TEXT=1 V82_WIDE=1 V82_PICK=1 V82_LONG=1
export V9_DEFAULT=1
export V9_ARC_COLOR_TTA=1 V9_CODE_DIVERSE_CODET=1 V9_CAST_MULTI_CROP=0
export V9_ARC_STAGGER=0 V9_CAST_PAIRWISE=0 V9_CODE_DOCTEST=0 V9_RIDDLE_COT=0
export V9_PIC_LEN_CHECK=0 V9_POEM_REV_ANCHOR=0 V9_MATH_CALC_RETRY=0
export V9_ARC_DSL_TURBO=1
cd runtime_v9_final
exec python -u connect_agent.py --judge-ip 127.0.0.1 --judge-port "${JUDGE_PORT:-8080}" --model-url "http://127.0.0.1:${V9_PORT:-28635}/v1/" --model "$(realpath -s ../base_mb)"
