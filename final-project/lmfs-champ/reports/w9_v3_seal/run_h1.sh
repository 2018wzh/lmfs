#!/usr/bin/env bash
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT="/data/lmfs2026/wzhgjz/final_project"
REPO="$ROOT/lmfs-champ-w9"
MODEL="$ROOT/runs/w9_v3_incremental_lr2e5/merged_ep1_s080"
BANKS="$ROOT/benchmark/banks"
OUT_DIR="$ROOT/reports/w9_v3_seal"
PYTHON_BIN="$ROOT/.venv-vllm/bin/python"
PORT=18084

mkdir -p "$OUT_DIR"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[H1] Stopping vLLM process group $VLLM_PID ..."
    kill -TERM -"$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    kill -KILL -"$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  sleep 2
  echo "[H1] GPU4 after cleanup: $(nvidia-smi -i 4 --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
}
trap cleanup EXIT INT TERM

echo "[H1] Starting vLLM on GPU 4 port $PORT for $MODEL ..."
setsid "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name team-model \
  --host 127.0.0.1 \
  --port "$PORT" \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.80 \
  --no-enable-prefix-caching \
  --mm-processor-cache-gb 0 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --chat-template "$REPO/serving/raw_image_template.jinja" \
  --chat-template-content-format openai \
  >"$OUT_DIR/h1_vllm.log" 2>&1 &
VLLM_PID=$!

READY=0
for i in $(seq 1 240); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[H1] ERROR: vLLM exited prematurely; tail of log:" >&2
    tail -n 40 "$OUT_DIR/h1_vllm.log" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    echo "[H1] vLLM /health 200 OK after ${i}s"
    break
  fi
  sleep 1
done
if [[ "$READY" -ne 1 ]]; then
  echo "[H1] ERROR: vLLM timed out waiting for /health" >&2
  exit 1
fi

echo "[H1] Running math_e3 ..."
cd "$REPO"
"$PYTHON_BIN" eval/bench_w9_dev28.py \
  --task math_e3 \
  --port "$PORT" \
  --model team-model \
  --banks-dir "$BANKS" \
  --out-dir "$OUT_DIR"

cp -f "$OUT_DIR/w9e3_math_k1_vs_k4_help.json" "$OUT_DIR/v3_s080_math_e3.json"

echo "[H1] Running Dev 56 Cast controls + inherited T* probe ..."
"$PYTHON_BIN" "$REPO/eval/run_h1_cast_controls.py" \
  --split dev \
  --port "$PORT" \
  --model team-model \
  --banks "$BANKS" \
  --cast-temperature 2.394996992501495 \
  --out "$OUT_DIR/v3_s080_cast_controls.json"

echo "[H1] ALL DONE"
