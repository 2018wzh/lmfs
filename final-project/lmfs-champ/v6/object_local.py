"""One authorized local-only Qwen4 simulator run. Tunnels close on completion."""
from pathlib import Path
import hashlib, json, os, re, subprocess, sys, threading, time, urllib.request

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
sys.path.insert(0,str(Path.home()/'.agents/skills/ssh-skill/scripts'))
from ssh_tunnel import SSHTunnel,find_available_port,get_tunnel_info_path
from config_v3 import SSHConfigLoaderV3

class Direct(SSHTunnel):
    def _load_config(self):
        assert (self.alias,self.remote_port) in [('RTX3090x2',18080),('L40',18575),
                                               ('RTX3090x2-via-n100',18080),('L40-via-wzh110',18575)]
        super()._load_config()
        if '-via-' in self.alias:
            jump=SSHConfigLoaderV3().get_connection_params('ecnu-n100')
            expected=self._connection_params.get('proxy_jump') or self._connection_params.get('proxyjump')
            assert expected in ('ecnu-n100',jump['user']+'@'+jump['hostname'])
            self._connection_params['proxyjump']='ecnu-n100'
            return
        assert not self._connection_params.get('proxyjump') and not self._connection_params.get('proxy_jump')

def tunnel(alias,port,services):
    local=find_available_port(25180,25280)
    s=Direct(alias,local,'127.0.0.1',port)
    info=get_tunnel_info_path(s.tunnel_id)
    if info and Path(info).exists():raise RuntimeError('busy')
    t=threading.Thread(target=s.start,daemon=True)
    t.start()
    services.append((s,t))
    for _ in range(450):
        if not t.is_alive():raise RuntimeError(alias+' failed')
        if s._running:break
        time.sleep(.1)
    assert s._running
    return f'http://127.0.0.1:{local}/v1'

def models(url):
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url+'/models',timeout=15) as r:
        return json.load(r)['data'][0]['id']

def run(label):
    os.environ['NO_PROXY']='127.0.0.1,localhost'
    assert label=='--probe' or re.fullmatch('[a-z0-9_]+',label)
    for f,h in [('experiments/object20/unseen_targets_48.json','588a130607f2bd17152d9aecb4392fde59cf26e06e6b950bcdd0d5fc72ace3f4'),
                ('harness/object_policy.py','79f9f034bdaf6fc408e63837d7eeee6bc727dbfa5594e6cc5dc3d0b54fbb449b'),
                ('contracts/prompt_protocol.py','0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473')]:
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
        if not f.startswith('experiments/'):assert (ROOT/f).read_bytes()==(BASE/'engine'/f).read_bytes()
    services=[]
    try:
        via='--via' in sys.argv[2:]
        teacher=tunnel('RTX3090x2-via-n100' if via else 'RTX3090x2',18080,services)
        assert models(teacher)=='qwen4-35b-a3b'
        student=tunnel('L40-via-wzh110' if via else 'L40',18575,services)
        if label=='--probe':
            print('Qwen4 verified; both SSH skill transports ready',flush=True)
            return
        assert models(student)=='team-model'
        out=BASE/'evidence'/label
        out.mkdir(parents=True,exist_ok=False)
        args=[sys.executable,'-B','-X','utf8','experiments/object20/run_student_gate4.py',
              '--student-endpoint',student,'--qengine-endpoint',teacher,
              '--targets-json','experiments/object20/unseen_targets_48.json',
              '--strategies','Adaptive-EF','--out-json',str(out/'summary.json'),'--out-jsonl',str(out/'games.jsonl')]
        with (out/'driver.log').open('x',encoding='utf8') as log:
            subprocess.run(args,cwd=ROOT,check=True,timeout=2800,stdout=log,stderr=subprocess.STDOUT)
        r=json.loads((out/'summary.json').read_text('utf8'))
        assert r['total_games']==r['valid_games']==192 and r['scoring_errors']==r['leakage_errors']==0
        assert r['max_qengine_concurrency']<=4
        print(r['summary'],r['elapsed_s'],flush=True)
    finally:
        for s,t in reversed(services):
            s._shutdown()
            t.join(timeout=3)
if __name__=='__main__':run(sys.argv[1])
