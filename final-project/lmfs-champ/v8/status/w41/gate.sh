exec 9>evals/w41/lock; flock -w 60 9 || exit 7
set -eu
R=$PWD
V=$R/../lmfs-v5
S=$R/../lmfs-v6/sprint7/vote_a/runner
gpu=${GPU:-1}
D=$R/evals/w41/$1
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
test "$gpu" = 1 || test "$gpu" = 0
source "$R/reports/w2_v8.env"
if [[ ${V9_RIDDLE_COT:-0} == 1 ]]; then
python3 - <<'PY'
from pathlib import Path
p=Path('harness/solvers.py')
s=p.read_text()
a=s.index('        res = await session.call_generate',s.index('    async def _answer(session: QuestionSession'))
b=s.index('    async def _generate(',a)
s=s[:a]+"""        import re
        prompt=prompt.split('\\n只输出最简答案。')[0]+'\\n用<clue>写18字以内的解题线索</clue>，换行只写答案。'
        res=await session.call_generate(GenerationRequest(prompt,max_tokens=32))
        if res is None:return None
        raw=(res.text or '').strip()
        m=re.fullmatch(r'<clue>[^<>\\n]{1,18}</clue>\\n([^\\n]+)',raw)
        return m[1].strip() if m else ''

"""+s[b:]
p.write_text(s)
PY
fi
export V8_LORA_ROUTE=${2:-0} CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID SPRINT_DEVICE_MIB=$(nvidia-smi -i $gpu --query-gpu=memory.total --format=csv,noheader,nounits) SPRINT_SEED=$3 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1
sed -i 's/--no-enable-prefix-caching/--enable-prefix-caching/g' serving/launch_vllm.py
if [[ $2 == 1 ]]; then
export V8_CAST_STITCH_MEAN=1 V8_LORA_RANK=${RANK:-32}
python3 - <<'PY'
from pathlib import Path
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
export V8_LORA_MAP=$4 V8_LORA_MODULES=$5
fi
if [[ -n ${ONLY:-} ]]; then
python3 - <<'PY'
from pathlib import Path
p=Path('eval/eval_dev.py')
s=p.read_text().replace('    args.out.mkdir(parents=True,exist_ok=True)','    questions=[q for q in questions if q.kind in __import__("os").environ["ONLY"].split(",")]\n    args.out.mkdir(parents=True,exist_ok=True)')
s=s[:s.index('    if len(details)!=448')]+'''    assert len(details)==len(questions)
    (args.out/"dev_v41_details.jsonl").write_text("".join(json.dumps(x)+chr(10) for x in details))
    print(len(details),sum(x["final_grade"]=="correct" for x in details))

'''+s[s.index('def main():'):]
with open("sprint_eval.py","a") as f:pass
q=Path("sprint_eval.py")
q.write_text(q.read_text().replace("    ev.main()", "    exec("+repr(s[s.index('async def run(args):'):s.index('def main():')])+",ev.__dict__)\n    ev.main()"))
PY
fi
python3 - <<'PY'
from pathlib import Path
q=Path('sprint_eval.py')
q.write_text(q.read_text().replace("    ev.main()",'''    orig_cancel=ev.cancel_pressure
    async def warm_cancel(backend):
        from serving.backend import subject_scope
        for k in backend.routes:
            with subject_scope(k):
                await backend.generate(ev.GenerationRequest("写一句关于青山的话。",max_tokens=8))
        await backend.generate(ev.GenerationRequest("Write a short paragraph about mountains.",max_tokens=64,ignore_eos=True))
        for attempt in range(3):
            try:return await orig_cancel(backend)
            except RuntimeError as e:
                print("preflight",e,flush=True)
                if attempt==2:
                    import inspect
                    print("DIAGNOSTIC cancel after 200ms",flush=True)
                    ns=dict(ev.__dict__)
                    exec(inspect.getsource(orig_cancel).replace("await asyncio.sleep(.08)","await asyncio.sleep(.20)"),ns)
                    return await ns["cancel_pressure"](backend)
    ev.cancel_pressure=warm_cancel
    ev.main()'''))
PY
sed -i '/if gpu_mib() > 40:/i\        subprocess.run(["free","-g"],check=True)\n        subprocess.run(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu","--format=csv"],check=True)' serving/launch_vllm.py
free -g
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
test $(free -g | awk '/Mem:/{print $7}') -ge 90
test $(nvidia-smi -i $gpu --query-gpu=memory.used --format=csv,noheader,nounits) -le 40
if pgrep -af '^([^ ]*/)?(python[^ ]* .*vllm.entrypoints|VLLM::|vllm serve)' ; then exit 8; fi
nvidia-smi -i $gpu --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 >../mem &
M=$!
trap 'kill $M; wait $M || true' EXIT
"$R/../lmfs-champ-v3/.venv-vllm/bin/python" -Bu sprint_eval.py --split dev --manifest "$PWD/contracts/split_manifest.json" --banks "$V/benchmark/banks" --model "${BASE:-$R/base_mb}" --port 1809$gpu --max-model-len 8192 --concurrency 4 --use-w7c-guards --enable-arc-cpu-solver --out "$D/dev28"
touch ../done
