set -eu
R=$PWD
V=$R/../lmfs-v5
S=$R/../lmfs-v6/sprint7/vote_a/runner
gpu=1
[[ $1 =~ ^[a-z0-9_]+$ && $2 =~ ^(0|64|128)$ && $3 =~ ^610[12]$ ]]
[[ -f evals/w10/r64/done && -f evals/w10/r128/done ]]
! pgrep -u "$USER" -f '^bash evals/w10/' || exit 2
D=$R/evals/w12/$1
while (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) < 16777216 )); do sleep 30; done
test ! -e "$D"
[[ $2 == 0 ]] || test -s "$R/loras/p305t_delta_r$2/adapter_model.safetensors"
test "$(nvidia-smi -i $gpu --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 40
test -z "$(nvidia-smi -i $gpu --query-compute-apps=pid --format=csv,noheader)"
mkdir -p "$D/runner/eval"
cp -r runtime/{contracts,harness,serving,sprint_eval.py} "$D/runner/"
cd "$D/runner"
cp "$S"/contracts/{build_split_manifest.py,split_manifest.json} contracts/
cp "$S"/serving/launch_vllm.py serving/
cp "$S"/eval/eval_dev.py eval/
cp "$S"/evaluate_v6.py .
sed -i 's/"-i","0"/"-i","1"/;s/!= "0"/!= "1"/;s/GPU 0/GPU 1/g' serving/launch_vllm.py
sed -i "s/\"-i\",\"1\"/\"-i\",\"$gpu\"/;s/!= \"1\"/!= \"$gpu\"/" serving/launch_vllm.py
sed -i '/async def solve(self,q):/a\        from serving.backend import subject_scope\n        with subject_scope(q.kind):return await self.scoped_solve(q)\n    async def scoped_solve(self,q):' sprint_eval.py
sed -i '/adapter=self.routes.get(_subject.get())/a\        with open("../routes.log","a") as log:print(_subject.get(),adapter,file=log)' serving/backend.py
source "$R/reports/w2_v8.env"
export V8_LORA_ROUTE=1 CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID SPRINT_DEVICE_MIB=$(nvidia-smi -i $gpu --query-gpu=memory.total --format=csv,noheader,nounits) SPRINT_SEED=$3 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1
sed -i 's/--no-enable-prefix-caching/--enable-prefix-caching/g' serving/launch_vllm.py
grep -q -- '--enable-prefix-caching' serving/launch_vllm.py
unset V8_LORA_MAP V8_LORA_MODULES ONLY
if [[ $2 == 0 ]]; then
 export V8_LORA_MAP='{}' V8_LORA_MODULES='{}'
else
 test -s "$CAST_PATH/adapter_model.safetensors"
 export V8_CAST_STITCH_MEAN=1 V8_LORA_RANK=$2
 python3 - <<'PY'
from pathlib import Path
p=Path('serving/backend.py')
s=p.read_text()
assert 'str(len(names))' in s
p.write_text(s.replace('str(len(names))','"8"'))
p=Path('harness/solvers.py')
s=p.read_text()
if 'CAST_STITCH_MEAN' not in s:
    anchor='        challenger = extra.best_name'
    assert s.count(anchor)==1
    p.write_text(s.replace(anchor,'''        if os.getenv("V8_CAST_STITCH_MEAN")=="1" and view and base.disagreement:
            mean = combine_cast_orders(names, base.per_shift_probs + extra.per_shift_probs, session.excluded_answers)
            if mean:
                return mean, dict(info, decision="stitch_mean")
'''+anchor))
PY
unset ONLY
export V8_LORA_MAP='{"picture":"delta","poem":"delta","riddle":"delta"}'
export V8_LORA_MODULES=$(printf '{"delta":"%s/loras/p305t_delta_r%s"}' "$R" "$2")
if [[ -n ${CAST_PATH:-} ]]; then
 export V8_LORA_MAP='{"picture":"delta","poem":"delta","riddle":"delta","cast":"cast-v2"}'
 export V8_LORA_MODULES=$(printf '{"delta":"%s/loras/p305t_delta_r%s","cast-v2":"%s"}' "$R" "$2" "$CAST_PATH")
fi
fi
echo "$V8_LORA_MAP $V8_LORA_MODULES GPU=$gpu seed=$SPRINT_SEED"
python3 - <<'PY'
from pathlib import Path
q=Path('sprint_eval.py')
q.write_text(q.read_text().replace("    ev.main()",'''    orig_cancel=ev.cancel_pressure
    async def warm_cancel(backend):
        from serving.backend import subject_scope
        for k in backend.routes:
            with subject_scope(k):
                await backend.generate(ev.GenerationRequest("写一句关于青山的话。",max_tokens=8))
        for attempt in range(3):
            try:return await orig_cancel(backend)
            except RuntimeError as e:
                print("preflight",e,flush=True)
                if attempt==2:raise
    ev.cancel_pressure=warm_cancel
    ev.main()'''))
PY
nvidia-smi -i $gpu --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 >../mem &
M=$!
trap 'kill $M' EXIT
"$R/../lmfs-champ-v3/.venv-vllm/bin/python" -Bu sprint_eval.py --split dev --manifest "$PWD/contracts/split_manifest.json" --banks "$V/benchmark/banks" --model "$R/base_mb" --port 1998$gpu --max-model-len 8192 --concurrency 4 --use-w7c-guards --enable-arc-cpu-solver --out "$D/dev28"
python3 - <<'PY'
import json,glob
log=open(glob.glob('../dev28/*server.log')[0]).read()
assert 'enforce_eager=False' in log and 'enable_prefix_caching=True' in log and 'Graph capturing finished' in log
assert json.load(open('../observed_profile.json'))['nominal_budget_mib']==16384
assert max(map(int,open('../mem')))*1048576<20000000000
m=json.load(open(glob.glob('../dev28/*summary.json')[0]))
assert m['total']==448 and not m['calib_requests'] and not m['locked_holdout_requests']
PY
touch ../done

