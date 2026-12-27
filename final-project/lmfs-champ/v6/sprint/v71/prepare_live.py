"""Assemble the actual tested program in an isolated directory with its recipe and checksums."""
from pathlib import Path
import hashlib,sys,os,subprocess,json,shutil,importlib.util,re
from worker import HOUSE,LOCAL,UUIDS,conf,valid_name,sha,idle,guard
from contextlib import contextmanager

def launch_model(gpu,tag,trial,accept,checker):
    w=HOUSE.parent
    assert not LOCAL and gpu in (4,5) and w.name=='v6_review_1224'
    trial=valid_name(trial);tag=valid_name(tag)
    model=HOUSE/tag
    assert (model/'exit').read_text().startswith('done 0 ')
    r=json.loads((model/'report.json').read_text())
    assert r['summary']['total']==448 and r['summary']['calib_requests']==r['summary']['locked_holdout_requests']==0
    assert not r['summary']['http_400_count'] and not r['summary']['error_tag_counts'].get('BACKEND_ERROR')
    assert not r['summary']['error_tag_counts'].get('TIMEOUT')
    base,stock,banks,py,lock=conf(gpu)
    name=r['recipe']['model']
    if name=='champion_v3_gen2':
        source=stock/'model'
        expected='75488277eca1221350439ef588647e12b62850965e15fb22bf3c19f23b0fbef1'
    else:
        release=HOUSE/valid_name(name)
        source=release/'model'
        meta=json.loads((release/'approved.json').read_text())
        assert meta['clean'] and meta['argmax_rate']==1.0
        expected=meta['weight']
    assert sha(source/'model.safetensors')==expected
    root=w/('candidate_v6_'+trial)
    evidence=w/('protocol_'+trial)
    assert not root.exists() and not evidence.exists()
    root.mkdir(mode=0o700);evidence.mkdir(mode=0o700)
    for f in ['harness','contracts','serving']:
        (root/f).mkdir()
        for src in (model/'runner'/f).iterdir():
            if src.suffix not in ['.py','.jinja'] or (f=='contracts' and src.name!='prompt_protocol.py'):continue
            assert sha(src)==r['recipe']['runtime'][src.relative_to(model/'runner').as_posix()]
            shutil.copyfile(src,root/f/src.name)
    (root/'model').symlink_to(source.resolve())
    launch=(HOUSE/r['recipe']['version']/'launch.py').read_text()
    a=launch.index("    gpu=os.getenv(")
    b=launch.index("    if gpu not in allowed",a)
    launch=launch[:a]+"    gpu=os.environ['LMFS_L40_SLOT']\n    allowed="+repr({str(gpu):UUIDS[gpu]})+"\n"+launch[b:]
    launch=launch.replace("'NVIDIA L40'","'NVIDIA GeForce RTX 5090'").replace('if used > 40','if used > 4')
    compile(launch,'launch.py','exec')
    (root/'launch.py').write_text(launch)
    (root/'start.sh').write_text('#!/bin/bash\nset -euo pipefail\ncd "$(dirname "$0")"\nexec ../env/bin/python -B -u launch.py\n')
    (root/'start.sh').chmod(0o700)
    metadata=dict(name=root.name,policy='policy08',build=r['recipe']['version'],weight_origin=name,dev_tag=tag,shared_profile=r['recipe']['profile'],
                  weights_sha256=expected,settings=r['recipe']['settings'],trace_schema=1,score=r['summary']['final_points'])
    (root/'candidate.json').write_text(json.dumps(metadata,indent=2))
    files={f.relative_to(root).as_posix():sha(f) for f in root.rglob('*') if f.is_file() and 'model' not in f.relative_to(root).parts}
    for f in (root/'model').iterdir():
        if f.is_file():files['model/'+f.name]=sha(f)
    assert files['model/model.safetensors']==expected
    (root/'manifest.sha256').write_text(''.join(d+'  '+k+'\n' for k,d in sorted(files.items())))
    old="5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3"
    # Use the unchanged arena and dev-only observer. Adapt only host, pinned identity, and package path.
    for template in [accept,checker]:
        code=Path(template).read_text()
        code=code.replace('/sata/public/zhw/lmfs-v6',w.as_posix()).replace("W.parent/'lmfs-v5'","W/'support'")
        code=code.replace("slot in ('0','1')","slot=="+repr(str(gpu))).replace("tag=='p305t_trace2'","tag=="+repr(trial)).replace(old,expected)
        compile(code,template,'exec')
        (evidence/Path(template).name).write_text(code)
    assert sha(w/'support/practice/pk.py')=='ac8c7a9684d3a3434209496bc0c38918426be2344c8331817d59ab1689a8eae9'
    assert sha(w/'support/live/rehearse.py')=='a8fe81350d8c53f86035b22948942188110554f213028c97973af4a73ebe684f'
    print('staged',trial,expected,len(files),flush=True)
    # The event loop holds its own GPU lock and shares a single HTTP backend between players.
    import fcntl
    port_lock=(HOUSE/'pk_ports.lock').open('a')
    fcntl.flock(port_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lease=guard(gpu,lock)
    env={k:v for k,v in os.environ.items() if not k.startswith(('V6_','V7_','V71_','LMFS_TRACE'))}
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',LMFS_L40_SLOT=str(gpu),
               PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TZ='Asia/Shanghai')
    with (evidence/'check.log').open('x') as log:
        subprocess.run([str(py),'-B','-u',str(evidence/Path(accept).name),trial,str(evidence)],cwd=w,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with (evidence/'trace_summary.json').open('x') as out:
        subprocess.run([sys.executable,'-B',str(evidence/Path(checker).name),str(evidence)],cwd=w,env=env,stdout=out,check=True)
    (evidence/'exit').write_text('done 0\n')
    print('passed',trial,flush=True)
if __name__=='__main__':launch_model(int(sys.argv[1]),*sys.argv[2:])
