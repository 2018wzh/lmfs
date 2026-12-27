"""Rehearse the identical installed runtime using its production prompt boundary.
Preserve the prior (unframed) probe failure and independently record each probe.
"""
import hashlib,json,os,fcntl,sys,subprocess,shutil
from pathlib import Path
from worker import HOUSE,conf,sha,guard,UUIDS,now
assert __debug__
w=HOUSE.parent
tag='vh71_live';p=w/('candidate_v6_'+tag);prior=w/('protocol_'+tag)
assert 'assert res.json()' in (prior/'check.log').read_text() and not (prior/'matches.log').exists()
assert (HOUSE/'vh71_b/exit').read_text().startswith('done 0 ')
assert not (HOUSE/'stop').exists()
d=w/'protocol_vh71_live_recheck'
assert not d.exists()
d.mkdir(mode=0o700)
assert json.loads((p/'candidate.json').read_bytes())['weights_sha256']=='3064e7f22a0dbbb5a3beab3d0ca8a6f04f1f5c5cf36f5231a1a7f21b5fa77ca5'
assert sha(p/'contracts/prompt_protocol.py')=='0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473'
source=(p/'harness/solvers.py').read_text()
assert "pp.PREFIXES['math']" in source and "pp.ANSWER_TRIGGER" in source
code=(prior/'accept_trace.py').read_text()
key="""            assert res.json()['choices'][0]['text'].strip()"""
patch="""            legacy=res.json()['choices'][0]
            from contracts import prompt_protocol as pp
            from harness.math_guard import strict_numeric
            prompt=pp.PREFIXES['math']+'\\n2+2=?\\n'+pp.ANSWER_TRIGGER
            res=h.post('http://127.0.0.1:18084/v1/completions',json=dict(model='team-model',prompt=prompt,add_special_tokens=False,temperature=0,max_tokens=32))
            res.raise_for_status()
            registered=res.json()['choices'][0]
            test=dict(legacy_nonempty=bool(legacy['text'].strip()),legacy_finish=legacy['finish_reason'],
                contract_nonempty=bool(registered['text'].strip()),contract_numeric_correct=strict_numeric(registered['text'])=='4',
                contract_finish=registered['finish_reason'],test='synthetic addition; runtime manifest unchanged')
            (out/'probe.json').write_text(json.dumps(test,indent=2))
            print('probe',test,flush=True)
            assert res.json()['choices'][0]['text'].strip()"""
assert code.count(key)==1
code=code.replace(key,patch)
compile(code,'accept_recheck.py','exec')
(d/'accept_recheck.py').write_text(code)
shutil.copyfile(prior/'trace_check.py',d/'trace_check.py')
meta=conf(4)
ports=(HOUSE/'pk_ports.lock').open('a')
fcntl.flock(ports,fcntl.LOCK_EX|fcntl.LOCK_NB)
lease=guard(4,meta[-1])
env={k:v for k,v in os.environ.items() if not k.startswith(('V6_','V7_','V71_','LMFS_TRACE'))}
env.update(LMFS_SHARED='1',LMFS_MAX_ACTIVE='4',LMFS_QUOTA_BYTES='20000000000',LMFS_BATCH_TOKENS='4096',
           CUDA_VISIBLE_DEVICES='4',CUDA_DEVICE_ORDER='PCI_BUS_ID',LMFS_L40_SLOT='4',PYTHONPATH=str(p),
           PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TZ='Asia/Shanghai')
with (d/'check.log').open('x') as fp:
    subprocess.run([str(meta[3]),'-B','-u',str(d/'accept_recheck.py'),tag,str(d)],env=env,cwd=w,check=True,stdout=fp,stderr=subprocess.STDOUT)
with (d/'trace_summary.json').open('x')as fp:
    subprocess.run([str(meta[3]),'-B',str(d/'trace_check.py'),str(d)],cwd=w,env=env,check=True,stdout=fp)
with (HOUSE/'vh71_live_profile.json').open('x') as fp:
    subprocess.run(['python3','-B',str(HOUSE/'trace_profile.py'),str(d)],cwd=HOUSE,check=True,stdout=fp)
(d/'exit').write_text('done 0\n')
print('rehearsal complete',now(),flush=True)
