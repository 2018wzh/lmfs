#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
exec bash "$(dirname "$0")/../start_v9_clean_server.sh"
