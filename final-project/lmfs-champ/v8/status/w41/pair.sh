set -eu
mkdir -p evals/w41
export GPU=$1 ONLY=$2
run(){
  local arm=$1 path=$2
  bash w41/gate.sh "$arm" 1 6101 "{\"$ONLY\":\"w41\"}" "{\"w41\":\"$PWD/loras/$path\"}" >"w41/$arm.log" 2>&1
  python3 - "$arm" <<'PY'
import json,sys,pathlib
d=pathlib.Path('evals/w41')/sys.argv[1]
a=list(map(json.loads,(d/'dev28/dev_v41_details.jsonl').open()))
assert len(a)==len(set(x['id'] for x in a))==56
assert 'w41' in (d/'routes.log').read_text()
print(sys.argv[1],sum(x['final_grade']=='correct' for x in a),sum(not (x['final'] or '').strip() for x in a),flush=True)
PY
}
if [[ $ONLY == cast ]]; then
 run castbase cast_kl_siglip/checkpoint
 run castnew cast_v9_contrastive/checkpoint
else
 RANK=128 run ridbase p305t_delta_r128
 V9_RIDDLE_COT=1 BASE=$PWD/../lmfs-v6/candidate_v6_p305t_trace2/model run ridnew riddle_cot_v9/checkpoint
fi
