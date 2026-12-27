"""Own a dedicated 20Q loopback deployment on the free second L40."""
from pathlib import Path
import subprocess,os,sys,time,signal,json,socket
import httpx
from serving.launch_vllm import command

root=Path(__file__).resolve().parent
os.chdir(root)
def main():
    dev=os.environ['CUDA_VISIBLE_DEVICES']
    assert Path(sys.prefix).name=='.venv-vllm' and dev in ('0','1')
    selected=sys.argv[1] if len(sys.argv)>1 else (root/'selected/name').read_text().strip()
    assert selected in ('full1/e2','full1/e1','full2','full3','arc_only','b4_run/e1','b4_run/e2','b5_run')
    j=json.loads((root/selected/'merge.json').read_text())
    assert not j['residual_lora'] and j['comparison']['argmax_rate']==1
    device=subprocess.check_output(['nvidia-smi','-i',dev,'--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).split(',')
    if device[0]!='NVIDIA L40' or int(device[1])>40 or int(device[2]):raise RuntimeError('L40 unavailable')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',18575))
    def stop(sig,frame):
        raise SystemExit(sig+128)
    signal.signal(signal.SIGTERM,stop)
    out=root/selected/'object_run'
    out.mkdir()
    trigger=out/'stop.20q'
    assert not trigger.exists()
    with (out/'vllm20.log').open('a') as log:
        cmd=command(18575,str(root/selected/'merged'),8192)+['--served-model-name','team-model']
        child=subprocess.Popen(cmd,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
    print('child',child.pid,'model',selected,flush=True)
    try:
        with httpx.Client(trust_env=False,timeout=3) as client:
            for _ in range(600):
                if child.poll()!=None:raise RuntimeError('vLLM startup failed')
                try:
                    if client.get('http://127.0.0.1:18575/v1/models').json()['data'][0]['id']=='team-model':break
                except httpx.HTTPError:pass
                time.sleep(1)
            else:raise TimeoutError('20Q vLLM')
        print('ready',time.time(),flush=True)
        deadline=time.monotonic()+6500
        while time.monotonic()<deadline and not trigger.exists():
            if child.poll()!=None:raise RuntimeError('vLLM exited')
            time.sleep(2)
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        for sig in [signal.SIGTERM,signal.SIGKILL]:
            try:os.killpg(child.pid,sig)
            except ProcessLookupError:break
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:pass
        print('stopped',child.poll(),flush=True)
if __name__=='__main__':main()
