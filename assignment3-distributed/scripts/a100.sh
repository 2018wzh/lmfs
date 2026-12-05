#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

usage() {
    printf '%s\n' 'Usage: a100.sh ready | sweep EXPERIMENT_IDS [tiny|full] | sweep parallel tp|pp|tp,pp tiny|official [export flags] | formal PRESET {--from-run DIR|--config FILE} WANDB_REFERENCE' >&2
    exit 2
}
mode=${1:-}
case "$mode" in ready|sweep|formal) shift;; *) usage;; esac
if [[ $mode == formal ]]; then
    (($# == 4)) || usage
    preset=$1
    case "$2" in
        --from-run) [[ -f $3/run.json ]] || usage;;
        --config) [[ -f $3 ]] || usage;;
        *) usage;;
    esac
fi
source /env/a3/bin/activate
python -c 'from a3.gpu_ready import require_allocated_a100; print(require_allocated_a100())'
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$OMP_NUM_THREADS}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONUNBUFFERED=1
root=${A3_RUN_ROOT:-$PWD/runs}
mkdir -p -- "$root"
root=$(realpath -- "$root")
export WANDB_CACHE_DIR=${WANDB_CACHE_DIR:-$root/.wandb-cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$root/.triton-cache}
export A3_IPC_CACHE=${A3_IPC_CACHE:-$root/.ipc-cache}
stamp=$(date -u +%Y%m%dT%H%M%S)-$$
runner=(torchrun --standalone --nproc-per-node=2 -m a3)

case "$mode" in
ready)
    (($# == 0)) || usage
    job="$root/ready-$stamp"
    mkdir -- "$job"
    "${runner[@]}" gpu-preflight --run "$job/devices"
    for probe in gemm_low graph_compute graph_collective ipc cce train_graph_compute train_graph_optim train_graph_full; do
        if ! "${runner[@]}" gpu-preflight --probe "$probe" --run "$job/devices-$probe" >"$job/$probe.log" 2>&1; then
            printf '%s disabled; inspect %s\n' "$probe" "$job/$probe.log" | tee -a "$job/optional-disabled.log"
        fi
    done
    python -m a3 contract --data data
    python -m a3 export --group wzhgjz --policy ieee --pp-policy ieee --row-chunks 1 --row-backend nccl \
        --pp-schedule 1f1b --publish-dir "$job/submission"
    publication="$job/submission/current.json"
    "${runner[@]}" parallel --mode accuracy --shapes official --tasks tp,pp --data data --module "$publication" --run "$job/accuracy"
    "${runner[@]}" parallel --mode bench --shapes official --tasks tp,pp --data data --module "$publication" --run "$job/bench"
    "${runner[@]}" train --preset xl --backend nccl --data data --validation official --steps 2 --logger local --run "$job/xl"
    manifest=$(python - "$job/xl" <<'PY'
import json
import sys
from pathlib import Path
base = Path(sys.argv[1]) / 'checkpoints'
print(base / json.loads((base / 'current.json').read_text())['generation'] / 'manifest.json')
PY
)
    "${runner[@]}" train --preset xl --backend nccl --data data --validation official --steps 1 --logger local --run "$job/xl" --resume "$manifest"
    printf '%s\n' "$job"
    ;;
sweep)
    if [[ ${1:-} == parallel ]]; then
        (($# >= 3)) || usage
        tasks=$2 shapes=$3
        shift 3
        case "$tasks" in tp|pp|tp,pp) ;; *) usage;; esac
        case "$shapes" in tiny|official) ;; *) usage;; esac
        job="$root/parallel-$stamp"
        mkdir -- "$job"
        python -m a3 export --group candidate --out "$job/candidate.py" "$@"
        common=(--tasks "$tasks" --shapes "$shapes" --data data --module "$job/candidate.py")
        "${runner[@]}" parallel --mode accuracy "${common[@]}" --run "$job/accuracy"
        if [[ $shapes == tiny && $tasks == *pp* ]]; then
            for m in 1 2 4 5; do
                "${runner[@]}" parallel --mode bench "${common[@]}" --microbatches "$m" --run "$job/bench-m$m"
            done
        else
            "${runner[@]}" parallel --mode bench "${common[@]}" --run "$job/bench"
        fi
        exit 0
    fi
    (($# >= 1 && $# <= 2)) || usage
    "${runner[@]}" matrix --ids "$1" --scale "${2:-tiny}" --backend nccl --steps 2 --data data --run "$root/sweep-$stamp"
    ;;
formal)
    run="$root/formal-$preset-$stamp"
    source_path=$(realpath -- "$3")
    "${runner[@]}" train --expected-architecture "$preset" --backend nccl --data data --validation official \
        --formal --wandb-verified-run "$4" --run "$run" "$2" "$source_path"
    ;;
esac
