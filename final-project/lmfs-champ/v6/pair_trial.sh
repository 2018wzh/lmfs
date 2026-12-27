#!/bin/bash
# Matched training-task and initial-weight control. The DPO branch incurs extra forward passes.
set -euo pipefail
export TZ=Asia/Shanghai
W=/sata/public/zhw/lmfs-v6
cd "$W"
test "$1" = 0 && test "$2" = pair_queue || exit 65
exec 7>pair_trial.lock
flock -n 7 || exit 75
for tick in {1..1500};do
 if test -s p305_code/exit;then break;fi
 if test -e stop_pairs;then exit 75;fi
 sleep 10
done
grep -q '^done 0 ' p305_code/exit
grep -q '^done 0 ' p2_same_policy04/exit
test -s p2_same_policy04/vs_b4.json
test "$(df -B1 --output=avail . | tail -1)" -gt 75161927680
echo 'd7bd14e86b54399e710a9c371a7a598ef9080aa1928dea0d30234ae78b327f1a  pools/preference/pairs.jsonl'|sha256sum -c -
ready(){
 local n=0
 while test "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)";do
  if test -e stop_pairs;then exit 75;fi
  if nvidia-smi -i 0 --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '{if ($1!="NVIDIA L40"||$2!="GPU-7680f438-f96d-00f7-766d-b0787597d204"||$3+0>40||$4+0!=0) bad=1} END{if(bad||NR!=1) exit 1}';then n=$((n+1));else n=0;fi
  if test "$n" = 2;then return 0;fi
  if test "$n" = 1;then sleep 3;else sleep 45;fi
 done
 return 75
}
for arm in pair_sft pair_dpo;do
 test ! -e "$arm" && test ! -e "${arm}_check" || exit 17
 ready
 echo "$arm $(date -Is)"
 (
   source "$W/common.sh" 0 "$arm"
   cd "$V"
   phase=train
   export PYTHONPATH="$V/training_lib:$V/deps:$V:$W"
   trainer/bin/python -B -u "$W/pref_pilot.py" "$arm" > "$D/train.log" 2>&1
   python3 -B -c 'import sys,json;d=json.load(open(sys.argv[1]));assert d["step"]==48 and d["total"]==192 and d["mode"]==sys.argv[2] and d["using_fixed_reference"]==(sys.argv[2]=="pair_dpo")' "$D/report.json" "$arm"
   phase=merge
   guard
   trainer/bin/python -B -u train/merge_control.py --base "$V/pilot/merged" --adapter "$D/learned" --out "$D/merged" --report "$D/merge.json" --scale 0.8 >"$D/merge.log" 2>&1
   python3 -B -c 'import sys,json;d=json.load(open(sys.argv[1]));assert not d["residual_lora"] and d["comparison"]["argmax_rate"]==1 and d["base"]["files"]["model.safetensors"]=="023ccf4119f459dd2a2bf0f5736832cf0ef9c0819d82a8112c4133d153af6086"' "$D/merge.json"
   phase=done
 )
 grep -q '^done 0 ' "$arm/exit"
 ready
 bash policy04/policy.sh 0 "${arm}_check" "$arm" anchor policy04 > "${arm}_check.log" 2>&1
 grep -q '^done 0 ' "${arm}_check/exit"
done
echo "completed $(date -Is)"
