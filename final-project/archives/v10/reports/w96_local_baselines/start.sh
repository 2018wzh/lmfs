set -eu
export NO_PROXY=127.0.0.1 no_proxy=127.0.0.1 CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PATH=/sata/public/zhw/lmfs-champ-v3/.venv-vllm/bin:$PATH
grep MemAvailable /proc/meminfo
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 125829120
test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 40000
python -c 'import socket,importlib.metadata as m;assert m.version("vllm")=="0.35.0";socket.socket().bind(("127.0.0.1",18092))'
vllm serve /sata/public/zhw/lmfs-v5/base --served-model-name w96 --host 127.0.0.1 --port 18092 --dtype bfloat16 --max-model-len 8192 --max-num-seqs 16 --gpu-memory-utilization 0.65 --enforce-eager --no-enable-prefix-caching >server.log 2>&1 &
pid=$!
echo $pid
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
python -u runner.py base

