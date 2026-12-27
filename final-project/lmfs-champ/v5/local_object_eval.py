"""Use the user's SSH skill to run local 20Q over temporary loopback-only tunnels."""
from pathlib import Path
import sys,subprocess,time,threading,urllib.request,json,os
script_dir=Path.home()/'.agents/skills/ssh-skill/scripts'
sys.path.insert(0,str(script_dir))
from ssh_tunnel import SSHTunnel,find_available_port,get_tunnel_info_path
from config_v3 import SSHConfigLoaderV3
class LocalService(SSHTunnel):
    def _load_config(self):
        super()._load_config()
        assert self.alias in ('RTX3090x2-via-n100','L40-via-wzh110')
        jump=SSHConfigLoaderV3().get_connection_params('ecnu-n100')
        expected=self._connection_params.get('proxy_jump')
        if expected not in ('ecnu-n100',jump['user']+'@'+jump['hostname']):
            raise ValueError('Unexpected jump host configuration')
        self._connection_params['proxyjump']='ecnu-n100'
def open_tunnel(alias,port,services):
    local=find_available_port(25180,25280)
    tunnel=LocalService(alias,local,'127.0.0.1',port)
    if get_tunnel_info_path(tunnel.tunnel_id) and Path(get_tunnel_info_path(tunnel.tunnel_id)).exists():raise RuntimeError('in-use tunnel')
    t=threading.Thread(target=tunnel.start,daemon=True)
    t.start()
    for _ in range(450):
        if not t.is_alive():raise RuntimeError(alias+' failed')
        if tunnel._running:break
        time.sleep(.1)
    if not tunnel._running:raise TimeoutError(alias)
    services.append(tunnel)
    return f'http://127.0.0.1:{local}/v1'
if __name__=='__main__':
    os.environ['NO_PROXY']='127.0.0.1,localhost'
    services=[]
    try:
        teacher=open_tunnel('RTX3090x2-via-n100',18080,services)
        assert json.load(urllib.request.urlopen(teacher+'/models',timeout=12))['data'][0]['id']=='qwen4-35b-a3b'
        student=open_tunnel('L40-via-wzh110',18575,services)
        if '--probe' in sys.argv:
            print('both tunnel transports ready; teacher healthy')
        else:
            assert json.load(urllib.request.urlopen(student+'/models',timeout=12))['data'][0]['id']=='team-model'
            base=Path(__file__).resolve().parent
            out=base/'evidence'/sys.argv[1]
            out.mkdir(exist_ok=False)
            root=base.parent
            args=[sys.executable,'-B','experiments/object20/run_student_gate4.py','--student-endpoint',student,
                  '--qengine-endpoint',teacher,'--targets-json','experiments/object20/unseen_targets_48.json',
                  '--strategies','Adaptive-EF','--out-json',str(out/'summary.json'),'--out-jsonl',str(out/'games.jsonl')]
            if '--small' in sys.argv:args+=['--limit','4']
            subprocess.run(args,cwd=root,check=True,timeout=6000)
    finally:
        for t in services:t._shutdown()
