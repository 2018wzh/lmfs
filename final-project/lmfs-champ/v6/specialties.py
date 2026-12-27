"""Dev-only diagnostics against an already started, verified local candidate."""
import json,hashlib,os,re,sys,subprocess,shutil
from pathlib import Path
W=Path('/sata/public/zhw/lmfs-v6')
V=W.parent/'lmfs-v5'
files={
    'live/cast_controls.py':'16b9731486b39b8be3f2663bafa404f268233cf067a0fef4c5c42a2430bc4aed',
    'live/bench_w9_dev28.py':'8e0cd3ce2073d46aa38b35df186bf9b91a976b245fddb6d5743dd29955b5f651',
    'eval/bench_r5_probes.py':'f5319be8cdfc3402e3c4f3e2121edbf80019136495154bdb8fddcf99d560524e',
    'eval/eval_dev.py':'1ec444a3f8036b9aec66e655cb39a9c699efc7a702c52cca75f43aecc5949d3f',
    'contracts/split_manifest.json':'166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
}
def load(p):return json.loads(p.read_text())
def prepare(tag,d):
    root=W/('candidate_v6_'+tag)
    meta=load(root/'candidate.json')
    assert root.resolve()==root and meta['name']==root.name and d.resolve().parent==W
    work=d/'probe'
    work.mkdir()
    for key in ['harness','serving','contracts']:
        shutil.copytree(root/key,work/key)
    for f,h in files.items():
        assert hashlib.sha256((V/f).read_bytes()).hexdigest()==h
        (work/f).parent.mkdir(exist_ok=True)
        shutil.copyfile(V/f,work/f)
    shutil.copyfile(V/'contracts/build_split_manifest.py',work/'contracts/build_split_manifest.py')
    assert hashlib.sha256((work/'contracts/prompt_protocol.py').read_bytes()).hexdigest()==meta['prompts_sha256']
    env={k:v for k,v in os.environ.items() if not k.startswith('V6_')}
    env.update(meta['settings'],PYTHONPATH=str(work),V6_POEM_TOKENIZER=str(root/'model'),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    # Only CPU judges, using the isolated server on the assigned device.
    subprocess.run([sys.executable,'-B','-c',
        'from live import bench_w9_dev28, cast_controls;from harness import solvers;from pathlib import Path;assert Path.cwd() in Path(solvers.__file__).parents'],
        check=True,cwd=work,env=env)
    return work,env,meta

def run(tag,d,precheck=False):
    assert re.fullmatch('[a-z0-9_]+',tag) and d.parent==W
    work,env,meta=prepare(tag,d)
    if precheck:
        print('CPU preflight complete',tag)
        return
    import httpx
    with httpx.Client(trust_env=False,timeout=4) as client:
        assert client.get('http://127.0.0.1:18084/v1/models').json()['data'][0]['id']=='team-model'
    output=d/'specialized'
    output.mkdir()
    banks=str(V/'benchmark/banks')
    for task in ['math_e3','arc_g2','code_d3','cast_controls']:
        if task=='cast_controls':
            args=['live/cast_controls.py','--split','dev','--banks',banks,'--out',str(output/'cast_controls.json')]
        else:
            args=['live/bench_w9_dev28.py','--task',task,'--banks-dir',banks,'--out-dir',str(output)]
        with (d/(task+'.log')).open('x') as log:
            print('begin',task,flush=True)
            subprocess.run([sys.executable,'-B',*args,'--manifest',str(work/'contracts/split_manifest.json'),'--port','18084','--model','team-model'],
                           cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
    data={}
    for path in sorted(output.glob('*.json')):
        x=load(path)
        assert x.get('calib_requests')==x.get('locked_holdout_requests')==0
        data[path.name]={k:v for k,v in x.items() if k not in ('per_question','details','rows','samples','cards') and not isinstance(v,list)}
    assert len(data)==4
    with (d/'specialties.json').open('x') as f:json.dump(dict(score_scope='Dev diagnostic ablations',tag=tag,weights=meta['weights_sha256'],runs=data),f,indent=2)
    print('specialties complete',tag)
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]).resolve(),'--precheck' in sys.argv[3:])
