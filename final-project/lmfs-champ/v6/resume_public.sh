#!/bin/bash
set -euo pipefail
umask 077
cd /sata/public/zhw/lmfs-v6
export TZ=Asia/Shanghai
exec 7>p305_retry.lock
flock -n 7 || exit 75
test ! -e p305_resume
test ! -e p305_anchor
grep -q '^evaluate 1 ' p305/exit
grep -q 'Cancellation pressure test failed' p305/eval.log
grep -q "'generation_token_delta': 0.0" p305/eval.log
test ! -e p305/dev28/dev_v41_pending_submissions.jsonl
python3 -B - <<'PY'
import json
from pathlib import Path
m=json.loads(Path('p305/merge.json').read_text())
assert m['comparison']['argmax_rate']==1 and not m['residual_lora'] and m['merged']['files']['model.safetensors']=='af3cc845714c0caed6bcb39946588833483db0a6a579e5c31acb74b345a501c3'
PY
free=0
while [ "$(date +%s)" -lt "$(date -d '2026-12-25 12:00' +%s)" ];do
 test ! -e stop_p305_wait
 if nvidia-smi -i 0 --query-gpu=name,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '{if($1!="NVIDIA L40"||$2!="GPU-7680f438-f96d-00f7-766d-b0787597d204"||$3+0>40||$4+0!=0)bad=1}END{if(bad||NR!=1)exit 1}';then free=$((free+1));else free=0;fi
 if [ "$free" -eq 2 ];then break;fi
 echo "checking slot0 $free $(date -Is)";sleep 35
done
test "$free" = 2
(
 set -- 0 p305_resume
 source "$PWD/common.sh"
 ln -s "$W/p305/merged" "$D/merged"
 ln -s "$W/p305/merge.json" "$D/merge.json"
 eval_dev "$W/p305/merged" "$D"
 phase=done
)
grep -q '^done 0 ' p305_resume/exit
python3 -B - <<'PY'
import json
from pathlib import Path
p=Path('p305')
r=Path('p305_resume')
assert (p/'dev28').resolve().parent==p.resolve()
assert not (p/'dev28_cancel_zero').exists()
assert list((p/'dev28').iterdir())==[p/'dev28/dev_v41_vllm_server.log']
d=json.loads((r/'dev28/dev_v41_summary.json').read_text())
run=json.loads((r/'dev28/dev_v41_run.json').read_text())
assert d['total']==448 and not d['locked_holdout_requests'] and not d['calib_requests'] and d['snapshot']=='local_bank_sha256'
assert all(v['generation_token_delta']>0 and v['running_requests_after']==0 for v in run['cancel_pressure'])
assert run['model_checkpoint_hash']==json.loads((p/'merge.json').read_text())['merged']['sha256']
(p/'dev28').rename(p/'dev28_cancel_zero')
(p/'dev28').symlink_to('../p305_resume/dev28',target_is_directory=True)
(p/'measure.exit').write_text((r/'exit').read_text().strip()+' recovered in p305_resume\n')
PY
echo "P305 recovered $(date -Is)"
bash policy04/policy.sh 0 p305_anchor p305_resume anchor policy04 >p305_anchor.log 2>&1
bash policy05/policy.sh 0 p305_aug p305_resume anchor policy05 >p305_aug.log 2>&1
echo "P305 first profiles done $(date -Is)"
