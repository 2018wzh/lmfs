set -eu
export CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
port=18091
echo $$ >w81/server.pid
exec ../lmfs-champ-v3/.venv-vllm/bin/vllm serve "$PWD/base_mb" --host 127.0.0.1 --port "$port" --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.47 --max-num-seqs 8 --max-num-batched-tokens 4096 --logprobs-mode processed_logprobs --no-enable-prefix-caching --mm-processor-cache-gb 0 --limit-mm-per-prompt '{"image":2,"video":0}' --chat-template "$PWD/w81/runner/serving/raw_image_template.jinja" --chat-template-content-format openai --enable-lora --max-loras 4 --max-lora-rank 128 --lora-modules pic3="$PWD/loras/picture_v3_delta_r128" cast-v8="$PWD/loras/cast_kl_siglip/checkpoint"
