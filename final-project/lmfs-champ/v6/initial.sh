#!/bin/bash
source /sata/public/zhw/lmfs-v6/common.sh
case "$tag" in
ref_b4) model="$V/b4_run/e2/merged";;
ref_a3) model="$V/arc_only/merged";;
*) exit 2;;
esac
eval_dev "$model" "$D"
phase=done
