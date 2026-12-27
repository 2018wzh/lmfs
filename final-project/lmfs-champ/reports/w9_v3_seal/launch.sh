#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/lmfs2026/wzhgjz/final_project/.venv-vllm/bin/python}"
GPU_ID="${GPU_ID:-4}"
VLLM_PORT="${VLLM_PORT:-18084}"
PK_HOST="${PK_HOST:-127.0.0.1}"
PK_PORT="${PK_PORT:-18101}"
JUDGE_IP="${JUDGE_IP:-}"
JUDGE_PORT="${JUDGE_PORT:-8080}"
CAST_TEMPERATURE="${CAST_TEMPERATURE:-2.394996992501495}"
ARC_BUDGET_S="${ARC_BUDGET_S:-4.0}"
SUBMIT_MARGIN_MS="${SUBMIT_MARGIN_MS:-300}"
OBJECT_POLICY="${OBJECT_POLICY:-adaptive_ef}"
ENABLE_MATH_MULTI_CALC="${ENABLE_MATH_MULTI_CALC:-true}"
LOG_DIR="${LOG_DIR:-$DIR/logs}"
mkdir -p "$LOG_DIR"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$DIR:${PYTHONPATH:-}"

VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill -TERM -"$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

setsid "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
  --model "$DIR/model" \
  --served-model-name team-model \
  --host 127.0.0.1 \
  --port "$VLLM_PORT" \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.80 \
  --no-enable-prefix-caching \
  --mm-processor-cache-gb 0 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --chat-template "$DIR/serving/raw_image_template.jinja" \
  --chat-template-content-format openai \
  >"$LOG_DIR/vllm.log" 2>&1 &
VLLM_PID=$!

for i in $(seq 1 180); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vLLM exited prematurely; see $LOG_DIR/vllm.log" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

PK_ARGS=(
  --host "$PK_HOST"
  --port "$PK_PORT"
  --backend-url "http://127.0.0.1:${VLLM_PORT}/v1/"
  --model "$DIR/model"
  --submit-margin-ms "$SUBMIT_MARGIN_MS"
  --cast-temperature "$CAST_TEMPERATURE"
  --arc-search-budget-s "$ARC_BUDGET_S"
  --object-policy "$OBJECT_POLICY"
  --arc-cpu-solver
  --code-codet
  --cast-ensemble
  --smart-help
  --help-if-free
)
if [[ "$ENABLE_MATH_MULTI_CALC" == "true" ]]; then
  PK_ARGS+=(--math-multi-calc)
fi
if [[ -n "$JUDGE_IP" ]]; then
  PK_ARGS+=(--judge-ip "$JUDGE_IP" --judge-port "$JUDGE_PORT")
fi

exec "$PYTHON_BIN" -m harness.pk_server "${PK_ARGS[@]}"
