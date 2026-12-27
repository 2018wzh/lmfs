#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/lmfs2026/wzhgjz/final_project"
SRC="$ROOT/lmfs-champ-w9"
GEN1="$ROOT/champion_v25_final"
STAGE="$ROOT/reports/w9_v3_seal/h4_stage"
SEAL="$ROOT/champion_v3_gen2"

echo "[H4] Assembling $SEAL (pure CPU) ..."
rm -rf "$SEAL"
mkdir -p "$SEAL/config" "$SEAL/contracts" "$SEAL/harness" "$SEAL/serving"

ln -s "../runs/w9_v3_incremental_lr2e5/merged_ep1_s080" "$SEAL/model"

# Copy clean contracts/, harness/, serving/ (no __pycache__ or .pyc)
cp "$SRC"/contracts/*.py "$SEAL/contracts/"
cp "$SRC"/harness/*.py "$SEAL/harness/"
cp "$SRC"/serving/*.py "$SRC"/serving/*.jinja "$SEAL/serving/"

# Copy sealed config, launch script, requirements, README
cp "$STAGE/gen2_config.json" "$SEAL/config/gen2_config.json"
cp "$STAGE/launch.sh" "$SEAL/launch.sh"
sed -i 's/\r$//' "$SEAL/launch.sh"
chmod +x "$SEAL/launch.sh"
bash -n "$SEAL/launch.sh"

cp "$GEN1/requirements.lock" "$SEAL/requirements.lock"
cp "$STAGE/README.md" "$SEAL/README.md"

# Build manifest.sha256 (all sealed files excluding manifest.sha256, plus model/model.safetensors & model/config.json)
cd "$SEAL"
{
  find README.md launch.sh requirements.lock config contracts harness serving -type f | sort
  echo "model/config.json"
  echo "model/model.safetensors"
} | xargs sha256sum > manifest.sha256

echo "[H4] Verifying champion_v3_gen2/manifest.sha256 ..."
sha256sum -c manifest.sha256
echo "[H4] champion_v3_gen2 manifest line count: $(wc -l < manifest.sha256)"

echo "[H4] Verifying champion_v25_final/manifest.sha256 (immutability check) ..."
cd "$GEN1"
sha256sum -c manifest.sha256
echo "[H4] champion_v25_final manifest line count: $(wc -l < manifest.sha256)"

echo "[H4] Listing $SEAL:"
ls -la "$SEAL"

echo "[H4] GPU 4 status:"
nvidia-smi -i 4 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

echo "[H4] SEAL COMPLETE"
