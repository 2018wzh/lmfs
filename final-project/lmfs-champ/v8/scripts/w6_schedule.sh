#!/usr/bin/env bash
set -eu
export PYTORCH_ALLOC_CONF=expandable_segments:True
start=$(cut -d. -f1 runs/w6a/start)
until_time() {
 local t=$(($1-$(date +%s)))
 if ((t>0)); then sleep "$t"; fi
}
until_time $((start+600))
bash scripts/w6bench.sh w6b B 596
until_time $((start+1200))
# Text-only trials cannot qualify B for production. Retest the conservative default.
bash scripts/w6bench.sh w6re A 596
date +%s.%N >status/w6bench.done
