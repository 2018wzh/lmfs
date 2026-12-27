#!/bin/bash
set -euo pipefail
W=/sata/public/zhw/lmfs-v6
V=/sata/public/zhw/lmfs-v5
cd "$W"
gpu=$1; tag=$2; adapter=$3; mode=$4; version=$5
[[ "$adapter" =~ ^[a-zA-Z0-9_]+$ && "$tag" =~ ^[a-zA-Z0-9_]+$ && "$version" =~ ^[a-zA-Z0-9_]+$ ]]
test "$mode" = forward || test "$mode" = clauses || test "$mode" = anchor || test "$mode" = title
test ! -e "$tag"
runtime="$W/$version/slot$gpu"
test -e "$runtime/verified"
case "$adapter" in
ref_b4) model="$V/b4_run/e2/merged";;
ref_a3) model="$V/arc_only/merged";;
*) model="$W/$adapter/merged";;
esac
for j in {1..480};do
 test -s "$W/$adapter/exit" && break
 sleep 10
done
grep -q '^done 0 ' "$W/$adapter/exit"
sleep 2
source "$W/common.sh"
cd "$runtime"
guard
export V6_ARC_RULES=1 V6_BALANCED_CAST=1 V6_POEM_WIDTH=3 V6_VERSE_MODE=$mode V6_POEM_REVERSE=1 V6_POEM_EARLY=0
if test "$version" = policy03;then
 export V6_ARC_RULES=2 V6_MATH_VIEWS=1 V6_CAST_DEBIAS=1 V6_CODE_TESTS=1
fi
if test "$version" = policy04;then
 export V6_MATH_SINGLE=guard
fi
if test "$version" = policy05;then
 export V6_MATH_SINGLE=guard V6_ARC_RULES=2 V6_CAST_DEBIAS=1
fi
if test "$version" = policy06;then
 export V6_MATH_SINGLE=guard V6_ARC_RULES=2 V6_MATH_VIEWS=1 V6_CODE_TESTS=1
fi
if test "$version" = policy07;then
 export V6_MATH_SINGLE=guard V6_ARC_RULES=2 V6_MATH_VIEWS=1 V6_CODE_TESTS=1 V6_NUMERIC_VOTE=1
fi
if test "$version" = policy08;then
 export V6_MATH_SINGLE=guard V6_ARC_RULES=2 V6_MATH_VIEWS=1 V6_CODE_TESTS=1
fi
if test "$version" = policy09;then
 export V6_MATH_SINGLE=guard V6_ARC_RULES=2 V6_CODE_TESTS=1
fi
if test "$version" = policy10;then
 export V6_MATH_SINGLE=guard V6_ARC_RULES=2 V6_CODE_TESTS=1 V6_REUSE_C0=1
fi
if test "$version" = policy11;then
 export V6_MATH_SINGLE=guard V6_ARC_RULES=3 V6_CODE_TESTS=1 V6_REUSE_C0=1
fi
if test "$version" = policy12;then
 export V6_MATH_SINGLE=guard V6_ARC_RULES=3 V6_MATH_VIEWS=1 V6_CODE_TESTS=1 V6_REUSE_C0=1
fi
env | grep '^V6_' | sort > "$D/settings.txt"
printf '%s %s %s\n' "$version" "$adapter" "$mode" > "$D/policy"
phase=integrate
echo "integrated $tag $(date -Is)"
PYTHONPATH="$runtime" "$PY" -B "$runtime/evaluate_v6.py" --model "$model" --split dev --max-model-len 8192 --concurrency 4 --port "$port" --use-w7c-guards --enable-arc-cpu-solver --out "$D/dev28" > "$D/eval.log" 2>&1
cd "$V"
python3 -B compare.py b4_run/e2 "$D" > "$D/vs_b4.json"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$runtime" "$PY" -B "$runtime/measure.py" "$D" > "$D/metrics.json"
cat "$D/metrics.json"
phase=done
