"""Verify the final candidate via its actual launcher with loopback-only probe and cleanup."""
import subprocess,time,hashlib,os,json,signal,socket,sys
import httpx
from pathlib import Path
root=Path.cwd()
assert root.as_posix()=='/sata/public/zhw/lmfs-v5'
tag=sys.argv[1] if len(sys.argv)>1 else 'A3'
branch={'A3':'arc_only','B4E1':'b4_run/e1','B4E2':'b4_run/e2','B5':'b5_run'}[tag]
folder=root/('candidate_v5_'+tag)
assert hashlib.sha256((folder/'manifest.sha256').read_bytes()).hexdigest()==('0946ee7c0c44b1f278bb17f61c99a7ba8644270c95cfe8e25a01d8118bcb02ae' if tag=='A3' else sys.argv[2])
for i in range(100):
 if 'cleanup [' in (root/branch/'live.log').read_text():break
 time.sleep(5)
else:raise TimeoutError('wait for rehearsal cleanup')
time.sleep(5)
env=dict(os.environ,PK_HOST='127.0.0.1',PK_PORT='18101',JUDGE_IP='',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
with open(tag+'_packaged_entry.log','w') as f:
    proc=subprocess.Popen(['bash','start.sh'],cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        with httpx.Client(trust_env=False,timeout=5) as c:
            for i in range(650):
                if proc.poll() is not None:raise RuntimeError('launcher exited')
                try:
                    r=c.get('http://127.0.0.1:18101/health')
                    if r.status_code==200 and r.text=='ready' and r.headers.get('x-lmfs-agent')=='1':break
                except httpx.HTTPError:pass
                time.sleep(1)
            else:raise TimeoutError('agent not ready')
            assert c.get('http://127.0.0.1:18084/v1/models').json()['data'][0]['id']=='team-model'
            r=c.post('http://127.0.0.1:18084/v1/completions',json={'model':'team-model','prompt':'[MATH]\n2+2=?','temperature':0,'max_tokens':8},timeout=30)
            r.raise_for_status()
            assert r.json()['choices'][0]['text'].strip()
            print('ready, team-model, nonempty HTTP 200',flush=True)
    finally:
        if proc.poll() is None:proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=45)
for port in (18084,18101,18102,18575):
    with socket.socket() as s:
        assert s.connect_ex(('127.0.0.1',port))!=0
subprocess.run(['sha256sum','-c','manifest.sha256'],cwd=folder,check=True)
print('closed and verified',flush=True)
