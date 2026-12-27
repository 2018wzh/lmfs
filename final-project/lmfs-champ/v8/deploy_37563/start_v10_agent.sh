#!/usr/bin/env bash
set -euo pipefail
cd /ai/lmfs2026/gjzwzh/v8
export CUDA_VISIBLE_DEVICES=0
source ./activate_v8.sh
JUDGE_IP=${JUDGE_IP:-172.23.166.133}
JUDGE_PORT=${JUDGE_PORT:-8080}
cd runtime_v10
exec python -u connect_agent.py --judge-ip "$JUDGE_IP" --judge-port "$JUDGE_PORT" --model-url "http://127.0.0.1:${V10_PORT:-28635}/v1/" --model "$(realpath -s ../base_mb)"
