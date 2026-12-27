#!/bin/bash
set -euo pipefail
cd /sata/public/zhw/lmfs-v5
export PYTHONPATH="$PWD/training_lib:$PWD/deps:$PWD" CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
exec 9>b4.lock
flock -n 9
test ! -e b4_run
phase=prep
trap 'echo "B4 $phase exit=$? $(date -Is)"' EXIT
echo '7294b157fc11adf4060fe30e8dcf66e97fbb1bd39c23697d9a838e4f2bb1fc87  verse4.jsonl'|sha256sum -c -
echo '8514fea3ab7f21f9c124f0486bed7f03780572c152e74f4a4b9d3b8b17629650  arc_only/checkpoint-epoch-000001/adapter_model.safetensors'|sha256sum -c -
mkdir -p b4
python3 - <<'PY'
from pathlib import Path
import random,json,collections
rng=random.Random(20261224)
rs=list(map(json.loads,open('verse4.jsonl')))
prior=list(map(json.loads,open('s1/train.jsonl')))
rng.shuffle(prior)
for kind,n in dict(code=100,cast=110,math=110,picture=100,riddle=80,arc=100,object=50).items():
 rs.extend([x for x in prior if x['kind']==kind][:n])
rng.shuffle(rs)
assert len(rs)==len(set(x['id'] for x in rs))==3200
assert all(x['meta']['split']=='train' for x in rs)
Path('b4/train.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rs))
PY
ln -sfn ../s1/images b4/images
sed "s/base=Path('data')/base=Path('b4')/" check_data.py >b4/pre.py
CUDA_VISIBLE_DEVICES='' trainer/bin/python -u b4/pre.py train.jsonl >b4_pre.log 2>&1
tail -1 b4_pre.log
source b4tail.sh
