set -eu
export CUDA_VISIBLE_DEVICES="$1"
m="$2"
while [ "$(wc -l < "$m.jsonl")" -lt 832 ]; do
    if ! kill -0 "$3" 2>/dev/null; then exit 1; fi
    sleep 10
done
if [ ! -e "$m.single.jsonl" ]; then
    .venv/bin/python -u single.py "$m"
fi
