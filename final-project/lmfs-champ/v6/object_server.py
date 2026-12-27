"""One-shot, loopback-only service for the symmetric 20Q proxy, after candidate selection."""
import os,sys,hashlib,re,socket,subprocess,time,signal,json
from pathlib import Path
import httpx

W=Path('/sata/public/zhw/lmfs-v6')
IDS=['GPU-7680f438-f96d-00f7-766d-b0787597d204','GPU-7ea835ed-bf5d-b1d1-ec4d-04d44effb0a2']
def main(tag,out):
    assert re.fullmatch('[a-z0-9_]+',tag) and out.parent==W and out.is_dir()
    root=W/('candidate_v6_'+tag)
    assert root.resolve()==root and root.is_dir()
    assert Path(sys.prefix).resolve()==(W/'env').resolve()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1')
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    meta=json.loads((root/'candidate.json').read_text())
    assert meta['name']==root.name and (root/'model/model.safetensors').is_file()
    assert hashlib.sha256((root/'harness/object_policy.py').read_bytes()).hexdigest()=='79f9f034bdaf6fc408e63837d7eeee6bc727dbfa5594e6cc5dc3d0b54fbb449b'
    subprocess.run(['sha256sum','-c','manifest.sha256'],cwd=root,stdout=subprocess.DEVNULL,check=True)
    info=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=name,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    name,uuid,memory,util=info
    assert name=='NVIDIA L40' and uuid==IDS[int(gpu)] and int(memory)<=40 and int(util)==0
    trigger=out/'stop.20q'
    assert not trigger.exists()
    with socket.socket() as sock:sock.bind(('127.0.0.1',18575))
    sys.path.insert(0,str(root))
    from serving.launch_vllm import command
    cmd=command(18575,str(root/'model'),8192)+['--served-model-name','team-model']
    assert cmd[cmd.index('--host')+1]=='127.0.0.1'
    def stop(sig,frame):raise SystemExit(sig+128)
    signal.signal(signal.SIGTERM,stop)
    env=dict(os.environ,PYTHONPATH=str(root),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1')
    with (out/'vllm20.log').open('x') as log:
        child=subprocess.Popen(cmd,cwd=root,start_new_session=True,stdout=log,stderr=subprocess.STDOUT,env=env)
    try:
        with httpx.Client(trust_env=False,timeout=3) as client:
            for _ in range(640):
                if child.poll() is not None:raise RuntimeError('startup failed')
                if trigger.exists():return
                try:
                    r=client.get('http://127.0.0.1:18575/v1/models')
                    if r.status_code==200 and r.json()['data'][0]['id']=='team-model':break
                except httpx.HTTPError:pass
                time.sleep(1)
            else:raise TimeoutError('startup')
        print('ready',tag,meta['weights_sha256'],time.time(),flush=True)
        deadline=time.monotonic()+3300
        while not trigger.exists():
            if time.monotonic()>deadline:raise TimeoutError('automatic service expiration')
            if child.poll() is not None:raise RuntimeError('student stopped')
            time.sleep(2)
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        for sig in [signal.SIGTERM,signal.SIGKILL]:
            try:os.killpg(child.pid,sig)
            except ProcessLookupError:break
            try:child.wait(timeout=25)
            except subprocess.TimeoutExpired:pass
        print('stopped',child.poll(),flush=True)
    with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',18575))!=0
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]).resolve())
