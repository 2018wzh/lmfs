#!/bin/bash
set -euo pipefail
W=/sata/public/zhw/lmfs-v6
V=/sata/public/zhw/lmfs-v5
cd "$W"
name=$1
[[ "$name" =~ ^[a-zA-Z0-9_]+$ ]]
test ! -e "$name"
echo "$2  $name.tgz" | sha256sum -c -
mkdir "$name"
cd "$name"
tar -xzf "../$name.tgz"
for gpu in 0 1;do
 r="$PWD/slot$gpu"
 mkdir "$r"
 cp -r engine/{contracts,harness,serving} "$r/"
 cp evaluate_v6.py measure.py "$r/"
 mkdir "$r/eval"
 cp "$V/eval/eval_dev.py" "$r/eval/"
 cp "$V/contracts/"{build_split_manifest.py,split_manifest.json} "$r/contracts/"
 cmp "$r/contracts/prompt_protocol.py" "$V/contracts/prompt_protocol.py"
 if test "$gpu" = 0; then a="$V";else a="$V/slot1"; fi
 cp "$a/serving/launch_vllm.py" "$r/serving/"
 ln -s "$V/benchmark" "$r/benchmark"
 ln -s "$V/practice" "$r/practice"
 (
   cd "$r"
   CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$r" /sata/public/zhw/lmfs-champ-v3/.venv-vllm/bin/python -B -c 'import evaluate_v6; from eval import eval_dev as ev; from pathlib import Path; assert ev.ROOT==Path.cwd(); assert len(ev.public_questions("dev",ev.ROOT/"contracts/split_manifest.json",ev.ROOT/"benchmark/banks"))==448' 2>check.log
 )
 touch "$r/verified"
done
