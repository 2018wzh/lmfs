#!/bin/bash
set -euo pipefail
umask 077
export TZ=Asia/Shanghai CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 LMFS_L40_SLOT=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/data/lmfs2026/wzhgjz/final_project
cd "$P/v6_review_1224"
test ! -e protocol_gen2
test "$(cat gen2_check.exit)" = 0
grep -q '^0 ' gen2_base/exit
grep -q '^0 ' gen2_policy08/exit
test "$(date +%s)" -lt "$(date -d '2026-12-25 18:00' +%s)"
exec 8>slot-4.lock
flock -n 8 || exit 75
mkdir protocol_gen2
trap 'rc=$?;echo "$rc $(date -Is)" >protocol_gen2/exit' EXIT
for j in 1 2;do
 nvidia-smi -i 4 --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |awk -F', ' '{print;if($1!="NVIDIA GeForce RTX 5090"||$2!="GPU-7b5daa81-aa14-2db9-e9b1-f097a3b79e9a"||$3+0>4||$4+0>0)bad=1} END{if(bad||NR!=1)exit 1}'
 sleep 3
done
python3 -B - <<'PY'
from pathlib import Path
import json,hashlib,shutil
R=Path.cwd()
p=R.parent
target=R/'candidate_v6_gen2_trace'
root=R/'payload/slot5'
(R/'env').symlink_to(p/'.venv-vllm')
for rel in ('harness','serving','contracts'):
 (target/rel).mkdir(exist_ok=True)
 for f in (root/rel).iterdir():
  dest=target/rel/f.name
  if dest.exists():continue
  if rel=='contracts' and f.name!='prompt_protocol.py':continue
  if f.suffix in {'.py','.jinja'}:shutil.copyfile(f,dest)
shutil.copyfile(R/'payload/slot4/serving/launch_vllm.py',target/'serving/launch_vllm.py')
s=R/'support';(s/'practice').symlink_to(p/'practice')
(s/'benchmark').mkdir()
(s/'benchmark/banks').symlink_to(R/'payload/dev')
(s/'live/contracts').mkdir()
shutil.copyfile(root/'contracts/split_manifest.json',s/'live/contracts/split_manifest.json')
(target/'model').symlink_to((p/'champion_v3_gen2/model').resolve())
(target/'start.sh').write_text('#!/bin/bash\nset -euo pipefail\nexec ../env/bin/python -B -u launch.py\n')
meta=dict(name=target.name,policy='policy08',trace_schema=1,weights_sha256='75488277eca1221350439ef588647e12b62850965e15fb22bf3c19f23b0fbef1',
 settings=dict(V6_ARC_RULES='2',V6_BALANCED_CAST='1',V6_CODE_TESTS='1',V6_MATH_SINGLE='guard',V6_MATH_VIEWS='1',V6_POEM_EARLY='0',V6_POEM_REVERSE='1',V6_POEM_WIDTH='3',V6_VERSE_MODE='title'))
(target/'candidate.json').write_text(json.dumps(meta))
files={str(f.relative_to(target)):hashlib.sha256(f.read_bytes()).hexdigest() for f in target.rglob('*') if f.is_file() and 'model' not in f.relative_to(target).parts}
files['model/model.safetensors']=meta['weights_sha256']
(target/'manifest.sha256').write_text(''.join(h+'  '+k+'\n' for k,h in sorted(files.items())))
PY
date -Is
"$P/.venv-vllm/bin/python" -B -u accept_trace.py gen2_trace "$PWD/protocol_gen2" > protocol_gen2/check.log 2>&1
python3 -B trace_check.py "$PWD/protocol_gen2" >protocol_gen2/trace_summary.json 2>protocol_gen2/inspect.log
date -Is
