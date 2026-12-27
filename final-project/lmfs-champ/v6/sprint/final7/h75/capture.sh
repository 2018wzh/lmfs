#!/bin/bash
# One-off export with a bounded outage. The original container is never replaced.
set -euo pipefail
cd /tmp/lmfs-v6-zhw-1224/final7/h75
export TZ=Asia/Shanghai
umask 077
old=3c81c32bc46d2a093cc55a25ae107efce189551cb42a4697fc01d3479c13c021
image=sha256:72abbdf6b79844aa8e0beb01a1fc13f0336cdb808aee3903e2beba426a702b7b
test "$(docker inspect --format '{{.Id}}' qengine)" = "$old"
test "$(docker inspect --format '{{.Image}}' qengine)" = "$image"
test "$(pwd -P)" = /tmp/lmfs-v6-zhw-1224/final7/h75
args=(--rm --network=none --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=300 --shm-size=1g --user "$(id -u):$(id -g)" --mount type=bind,src=/root/QEngine/models/qwen4-35b-a3b-uncensored-kf4,dst=/teacher,readonly --mount type=bind,src="$PWD",dst=/job -e HOME=/tmp -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e TOKENIZERS_PARALLELISM=false -e LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 --entrypoint /opt/venv/bin/python3)
test -f teacher_inputs.zip
job="lmfs-v75-export-${1:?job required}"
[[ $job =~ ^lmfs-v75-export-[a-z0-9]{1,8}$ ]]
control="$job.state"
status(){ docker inspect -f '{{.State.Running}}' "$old"; }
cleanup(){
  if [ "$(docker inspect --format '{{index .Config.Labels "lmfs.v75"}}' "$job" 2>/dev/null || :)" = "$job" ];then
    docker stop -t 12 "$job" >/dev/null || :
  fi
  if [ "$(status)" = false ];then
    echo "restoring original $old $(date -Is)"
    docker start "$old" >/dev/null || sleep 3
    if [ "$(status)" = false ];then docker start "$old" >/dev/null;fi
  fi
  for i in {1..360}; do
    if curl --noproxy '*' -fsS -m 2 http://127.0.0.1:18080/health >/dev/null 2>&1;then
      echo "restored $(date -Is)" | tee "$control"
      return 0
    fi
    sleep 2
  done
  echo "RESTORATION NOT READY" >&2
  return 2
}
if [ "${2:-}" = safety ];then
  # Independent guard if the main runner fails between the stop and the EXIT trap.
  for i in {1..180};do
    if grep -q '^restored ' "$control" 2>/dev/null;then exit 0;fi
    if ! kill -0 "${3:?}" 2>/dev/null;then break;fi
    sleep 5
  done
  cleanup
  exit
fi
test "$(date +%s)" -lt "$(date -d '2026-12-25 10:30' +%s)"
test "$(cat ../aux.exit)" = 0;test ! -e ../stop
test ! -e "$control"; test ! -f stop;test ! -f features.npz
exec 7>../../teacher.lock
flock -n 7 || exit 75
if docker inspect "$job" >/dev/null 2>&1;then exit 67;fi
test "$(status)" = true
test "$(docker inspect -f '{{.HostConfig.AutoRemove}}' "$old")" = false
devs=(--device=nvidia.com/gpu=0 --device=nvidia.com/gpu=1 -e CUDA_VISIBLE_DEVICES=0,1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID)
run(){ docker run --name "$job" --label "lmfs.v75=$job" "${args[@]}" "${devs[@]}" "${profile[@]}" "$image" -B -u /job/qengine_export.py "$1"; }
profile=()
echo '3dbd1c31b5e3ab099f3e50c7b6636d27ec5f10a296abb47c79847d63a766ba8a  qengine_export.py
f40122aefafd9d63fddcfd782217dcbf3df83a5716b4f52e6fec23ae5d984076  teacher_inputs.zip'|sha256sum -c -
run check
echo "preflight finished $(date -Is)"
python3 -B - <<'PY'
from urllib.request import build_opener,ProxyHandler
import json,subprocess,time
api=build_opener(ProxyHandler({}))
expected=['GPU-d64f9bdc-a7c2-5cf9-03cb-59f6bd5d6b6a','GPU-731563f2-39e4-51f8-89a6-a52373521fd5']
assert json.load(api.open('http://127.0.0.1:18080/v1/models',timeout=4))['data'][0]['id']=='qwen4-35b-a3b'
prev=None
for i in range(4):
    if i:time.sleep(4)
    resp=api.open('http://127.0.0.1:9393/metrics',timeout=4).read().decode()
    v={s.split()[0]:float(s.split()[1]) for s in resp.splitlines() if s.startswith('qengine_') and len(s.split())==2}
    assert v['qengine_active_sequences']==v['qengine_queued_requests']==0
    assert prev is None or prev==v['qengine_requests_total']
    prev=v['qengine_requests_total']
    devs=subprocess.check_output(['nvidia-smi','-i','0,1','--query-gpu=uuid,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
    assert [s.split(',')[0] for s in devs]==expected and all(int(s.split(',')[1])==0 for s in devs)
    print('idle',i+1,flush=True)
PY
test ! -e stop; test ! -e ../stop
trap 'rc=$?;trap - EXIT; cleanup || exit 90;echo "exit $rc $(date -Is)";exit "$rc"' EXIT
trap 'exit 143' TERM HUP INT
echo "stopping $(date -Is)" | tee "$control"
nohup setsid bash "$0" "$1" safety "$$" 7>&- >"$job.guard" 2>&1 </dev/null &
docker stop -t 42 "$old" >/dev/null
test "$(status)" = false
for i in {1..25};do
 if nvidia-smi -i 0,1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits|awk -F, '$1>160 || $2>0{x=1}END{exit(x||NR!=2)}';then break;fi
 sleep 1
done
nvidia-smi -i 0,1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits|awk -F, '$1>160 || $2>0{x=1}END{exit(x||NR!=2)}'
echo "devices ready $(date -Is)"
if ! [ -s visual.json ];then
  profile=(-e QE_VISION_STREAM=0 -e QE_VISION_ONDEMAND=0)
  run vision
fi
test ! -e stop; test ! -e ../stop
if ! [ -s language.json ];then
  profile=(-e FLASH_PAR=tp -e CUDA_MODULE_LOADING=LAZY)
  run language
fi
profile=()
run pack
date -Is
