#!/usr/bin/env bash
set -euo pipefail
cd /ai/lmfs2026/gjzwzh/v8
export CUDA_VISIBLE_DEVICES=0
source ./activate_v8.sh
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
export CUDA_VISIBLE_DEVICES=0
port=${V10_PORT:-28635}
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
[[ $free =~ ^[0-9]+$ && $free -ge 25000 ]] || { echo "GPU 0 free: $free MiB, need 25000" >&2; exit 1; }
python - "$port" <<'PY'
import socket, sys
port = int(sys.argv[1])
if not 1 <= port <= 65535:
    sys.exit("Invalid V10_PORT")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", port))
PY
python -c 'from importlib.metadata import version; assert version("vllm") == "0.35.0"'
exec vllm serve "$PWD/base_mb" --host 127.0.0.1 --port "$port" --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.21 --max-num-seqs 8 --max-num-batched-tokens 4096 --logprobs-mode processed_logprobs --no-enable-prefix-caching --mm-processor-cache-gb 0 --limit-mm-per-prompt '{"image":2,"video":0}' --chat-template "$PWD/runtime_v10/serving/raw_image_template.jinja" --chat-template-content-format openai --enable-lora --max-loras 4 --max-lora-rank 128 --lora-modules pic3="$PWD/loras/picture_v3_delta_r128" cast-v8="$PWD/loras/cast_kl_siglip"
