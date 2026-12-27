#!/usr/bin/env bash
# Run on target5090 from an independent W10 checkout. Never write into a release.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO/.."
ROOT="$PWD"
RUN="$ROOT/runs/w10_v4_incremental_lr15e6"
TRAIN="$ROOT/.venv-train-fla/bin/python"
DATA="$ROOT/datasets/w10_v4/v4_train.jsonl"
INIT="$ROOT/runs/w9_v3_incremental_lr2e5/checkpoint-epoch-000001"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,5
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$REPO:$ROOT"
echo "a4099b427a0c5d460c6ea0bfd8dd88a8e4152fa6d320c8006c7d39a2425e65e4  $INIT/adapter_model.safetensors" | sha256sum -c -
"$TRAIN" - <<'PY'
import hashlib,json
from pathlib import Path
data = Path("datasets/w10_v4/v4_train.jsonl")
audit = json.loads(data.with_name("v4_audit.json").read_text())
pre = json.loads(Path("reports/w10_v4/preflight.json").read_text())
assert pre["total"] == pre["tokenized"] == audit["total_rows"] == 7421
assert not pre["errors"] and not pre["overlong"] and pre["decoded_images"] == pre["image_count"] > 0
assert audit["leakage_audit"]["passed"] and audit["bank52_leakage_hits"] == audit["leakage_audit"]["total_hits"] == 0
assert audit["admitted"]["poem_protect"] == 400
assert hashlib.sha256(data.read_bytes()).hexdigest() == audit["dataset_sha256"] == pre["files"][data.name]["sha256"]
print("preflight passed", pre["total"], pre["decoded_images"], pre["token_distributions"]["total"])
PY
nvidia-smi -i 4,5 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '{print; if (($1!=4 && $1!=5)||$2+0>4||$3+0!=0) bad=1} END {if (bad || NR!=2) exit 1}'
mkdir "$RUN"
trap 'echo "W10 exit $? at $(date -Is)"' EXIT
echo "DDP start $(date -Is)"
"$TRAIN" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 "$REPO/train/train_lora.py" \
  --mode v1 --data "$DATA" --out "$RUN" --init-adapter-from "$INIT" \
  --epochs 1 --grad-accum 8 --max-length 8192 --lr 1.5e-5 --task-weights '{"poem":1.5}' \
  --save-steps 155 --save-total-limit 1 >"$RUN/train.log" 2>&1
"$TRAIN" - "$RUN" <<'PY'
import json,sys
from pathlib import Path
r = json.loads((Path(sys.argv[1]) / "report.json").read_text())
assert r["loaded_lora_tensors"] == 400 and r["epoch"] == 1 and r["step"] == 464
assert {a["physical_gpu"] for a in r["records"]} == {4,5}
assert all(a["fast_path"]["fla_modules"] == 24 for a in r["records"])
print("DDP complete", r["step"], r["dataset_hash"])
PY
