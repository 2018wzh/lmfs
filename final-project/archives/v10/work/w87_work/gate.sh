set -eu
umask 077
R=$PWD
export CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID SPRINT_SEED=6101 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 NO_PROXY=127.0.0.1 no_proxy=127.0.0.1
source reports/w2_v8.env
export V8_ARENA_P0=0
export V8_DEFAULT=1 V8_LORA_ROUTE=1 V8_LORA_MAP='{"picture":"pic3","riddle":"pic3","cast":"cast-v8"}' V8_CAST_STITCH_MEAN=1 V8_CAST_CLAHE=0 V8_OBJECT_COMP=0 V8_OBJECT_ADAPTIVE=0 V6_POEM_TOKENIZER="$PWD/base_mb" V74_NUMERIC=0 V74_OBJECTS=0 V78_EVIDENCE=0 V76_CASES=1 V74_MINIMUM=1 V82_ON=1 V82_VIEW=1 V82_TEXT=1 V82_WIDE=1 V82_PICK=1 V82_LONG=1
export V9_DEFAULT=1
export V9_ARC_COLOR_TTA=1 V9_CODE_DIVERSE_CODET=1 V9_CAST_MULTI_CROP=0
export V9_ARC_STAGGER=0 V9_CAST_PAIRWISE=0 V9_CODE_DOCTEST=0 V9_RIDDLE_COT=0
export V9_PIC_LEN_CHECK=0 V9_POEM_REV_ANCHOR=0 V9_MATH_CALC_RETRY=0
export V9_ARC_DSL_TURBO=0 V8_ARC_DSL_V2=0 V81_RELATION=0 V8_OBJECT_COMP=0 V8_OBJECT_ADAPTIVE=0 V78_EVIDENCE=0 V74_NUMERIC=0 V7_MATH_FACTS=0 V8_MATH_V2=0 V8_ARENA_P0=0 V74_OBJECTS=0 V71_ARC_CHECK=0 V6_ARC_RULES=0
export V10_DEFAULT=1 V10_MATH_CLEAN=1 V10_ARC_PURE_PROGRAM=1 V10_GAME_POLICY=1
export V10_PIC_EXTRACT=0 V10_CAST_TOP2=0 V10_RIDDLE_TIR=0
pid=$(cat w87/server.pid)
test "$pid" = 322812
cp -r runtime_v10_w87 w87/runner
sed "s@/proc/2896429/@/proc/$pid/@" w80/runner/sprint_eval.py >w87/runner/sprint_eval.py
sed -i "s/'-i','0'/'-i','1'/" w87/runner/serving/launch_vllm.py
grep -q "'-i','1'" w87/runner/serving/launch_vllm.py
cd w87/runner
export PYTHONPATH=$PWD
until curl -fsS http://127.0.0.1:18091/health 2>/dev/null; do kill -0 "$pid"; sleep 4; done
run_arm(){
 export ONLY=$1 V10_ARC_PROG_REPAIR=$3 V10_ARC_DEEP_TTA=$4 V10_MATH_DEEP_CALC=$5 V10_CODE_DEEP_DEBUG=$6
 echo "$2 $(date)"
 test ! -e "../$2"
 kill -0 "$pid"
 free -g
 test $(free -g | awk '/Mem:/{print $7}') -ge 120
 "$R/../lmfs-champ-v3/.venv-vllm/bin/python" -Bu sprint_eval.py --split dev --banks "$R/../lmfs-v5/benchmark/banks" --model "$R/base_mb" --port 18091 --max-model-len 8192 --concurrency 1 --use-w7c-guards --out "$R/w87/$2"
}
run_arm arc arc0 0 0 0 0
run_arm arc repair 1 0 0 0
run_arm arc tta 0 1 0 0
if python3 -c 'import json; a,b,c=[json.load(open("../"+d+"/stats"))["score"] for d in ("arc0","repair","tta")];exit(min(b,c)<a)'; then run_arm arc both 1 1 0 0; fi
run_arm math math0 0 0 0 0
run_arm math calc 0 0 1 0
run_arm code code0 0 0 0 0
run_arm code debug 0 0 0 1
echo COMPLETE
if grep -aq runtime_v10_w87 /proc/$pid/cmdline; then kill -TERM "$pid"; fi