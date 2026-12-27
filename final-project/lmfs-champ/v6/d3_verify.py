"""Versioned replay of D3 from the selected package. Test adapter change only."""
import hashlib, json, os, subprocess, sys, shutil
from pathlib import Path
from specialties import W,V,prepare
tag='p305t_title'
root=W/('candidate_v6_'+tag)
D=W/'d3_verified'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def preflight():
    D.mkdir()
    work,env,meta=prepare(tag,D)
    lock=json.loads((W/'chosen/p305t_title.json').read_text())
    assert meta['weights_sha256']==lock['weights'] and sha(root/'manifest.sha256')==lock['sha256']
    assert (W/'obj_title/confirm.done').exists()
    h=work/'harness/code_codet.py'
    fixed=W/'code_matrix_v2.py'
    assert sha(h)=='e62618ac72791441f96ac50b3bdc9238dbf456e475fc959f1f99575fb6e6a34e'
    assert sha(fixed)=='dc0a7653cab95d610c28ed731c2286dcfd5ff4ad329d8cb8863d438f86d75d75'
    def apart(path):
        s=path.read_text()
        return s.split('def _normalize_matrix_result(')[0],s.split('HIGH_T_K6_CODE_SPECS:')[1]
    assert apart(h)==apart(fixed)
    shutil.copyfile(fixed,h)
    src="""from harness.sandbox import SandboxPool
from harness.code_codet import _normalize_matrix_result
with SandboxPool(2) as p:
    r=p.verify_code_matrix(['def f(x):\\n    return x+1','def f(x):\\n    return 2'],['assert f(1)==2','assert f(2)==2'])
assert [x['passed'] for x in r]==[1,2]
fixed=_normalize_matrix_result(r,2,2)
assert [[u['passed'] for u in x['results']] for x in fixed]==[[True,False],[True,True]]
live=_normalize_matrix_result([{'results':x['cases'],'crash':False} for x in r],2,2)
assert fixed==live
"""
    subprocess.run([sys.executable,'-B','-c',src],cwd=work,env=env,check=True)
    (D/'preflight.json').write_text(json.dumps(dict(work=str(work),weights=lock['weights'],sha256=sha(h),
        unchanged_runtime=sha(root/'harness/code_codet.py'),changed_scope='probe copy, matrix adapter only',
        test=[[True,False],[True,True]],runs=2),indent=2))
    print('preflight ok',flush=True)

def run():
    import httpx
    test=json.loads((D/'preflight.json').read_text())
    work=D/'probe'
    assert test['sha256']==sha(work/'harness/code_codet.py') and test['unchanged_runtime']==sha(root/'harness/code_codet.py')
    assert test['weights']==json.loads((W/'chosen/p305t_title.json').read_text())['weights']
    assert (W/'obj_title/finished_games').is_file() and not (W/'obj_title/exit').exists()
    env={k:v for k,v in os.environ.items() if not k.startswith('V6_')}
    env.update(json.loads((root/'candidate.json').read_text())['settings'],PYTHONPATH=str(work),
               PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    with httpx.Client(trust_env=False,timeout=6) as client:
        assert client.get('http://127.0.0.1:18575/v1/models').json()['data'][0]['id']=='team-model'
    results=[]
    for idx in range(test['runs']):
        out=D/('r'+str(idx+1))
        out.mkdir()
        with (out/'stdout.log').open('x') as f:
            subprocess.run([sys.executable,'-B','live/bench_w9_dev28.py','--task','code_d3',
                            '--banks-dir',str(V/'benchmark/banks'),'--manifest',str(work/'contracts/split_manifest.json'),
                            '--out-dir',str(out),'--port','18575','--model','team-model'],
                           cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=650,check=True)
        r=json.loads((out/'w9d3_high_t_codet_dev56.json').read_text())
        assert r['total']==56 and r['split']=='dev' and not r['calib_requests'] and not r['locked_holdout_requests']
        keep={k:v for k,v in r.items() if not isinstance(v,list)}
        results.append(keep)
        print(idx+1,keep['arms'],keep['gate_pass'],flush=True)
        (D/'results.json').write_text(json.dumps(dict(preflight=test,trials=results),indent=2))
    print('complete',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--preflight':preflight()
    elif sys.argv[1]=='--run':run()
    else:raise ValueError('unsupported action')
