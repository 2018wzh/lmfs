"""Assemble the actual tested program in an isolated directory with its recipe and checksums."""
from pathlib import Path
import hashlib,sys,os,subprocess,json,shutil,importlib.util,re
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v71'))
from worker import HOUSE,LOCAL,UUIDS,conf,valid_name,sha,idle,guard
from contextlib import contextmanager

def launch_model(gpu,tag,trial,accept,checker):
    w=HOUSE.parent
    import datetime
    t=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    assert __debug__ and t<datetime.datetime(2026,12,25,20,0,tzinfo=t.tzinfo)
    assert not (HOUSE/'stop').exists() and not (HOUSE/'final7/stop').exists()
    assert sha(HOUSE/'v71/worker.py')=='4685a8c45faa8c274b78d9ea33a12e5186dbdaf5ceac4bd844d944527a2605e9'
    assert sha(w/'replay_audit.py')=='9414fc69b3461e8c2cb6ee5c821e2939fed30399b8a5f87c9f965ef0cc031690'
    assert not LOCAL and gpu in (4,5) and w.name=='v6_review_1224'
    trial=valid_name(trial);tag=valid_name(tag)
    model=HOUSE/tag
    assert (model/'exit').read_text().startswith('done 0 ')
    r=json.loads((model/'report.json').read_text())
    assert r['recipe']['slot']==gpu and r['recipe']['uuid']==UUIDS[gpu]
    assert r['recipe']['active_limit']==4 and r['recipe']['questions_in_flight']==2
    assert r['summary']['snapshot']=='local_bank_sha256'and r['summary']['independent_total']==392
    assert sum(x['empty']for x in r['by_kind'].values())==0
    assert r['metadata']['peak_observed_gpu_mib']*1048576<20_000_000_000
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
    assert shutil.disk_usage(w).free>35*2**30
    expected_files={'chat_template.jinja','config.json','generation_config.json','model.safetensors','processor_config.json','tokenizer.json','tokenizer_config.json'}
    assert {p.name for p in source.iterdir()if p.is_file()}==expected_files
    (root/'model').mkdir()
    for name_model in sorted(expected_files):
        f=source/name_model
        assert f.is_file() and f.resolve().is_relative_to(w)
        shutil.copyfile(f,root/'model'/name_model)
    assert all(not p.is_symlink() for p in root.rglob('*'))
    launch=(HOUSE/r['recipe']['version']/'launch.py').read_text()
    a=launch.index("    gpu=os.getenv(")
    b=launch.index("    if gpu not in allowed",a)
    launch=launch[:a]+"    gpu=os.environ['LMFS_L40_SLOT']\n    allowed="+repr({str(gpu):UUIDS[gpu]})+"\n"+launch[b:]
    launch=launch.replace("'NVIDIA L40'","'NVIDIA GeForce RTX 5090'").replace('if used > 40','if used > 4')
    from entrypoints import probe
    launch=probe(launch)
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
    env={k:v for k,v in os.environ.items() if not k.startswith(('V6_','V7_','V71_','V72_','V73_','V74_','V75_','V76_','LMFS_TRACE'))}
    env.update(PYTHONPATH=str(root),LMFS_SHARED='1',LMFS_MAX_ACTIVE='4',LMFS_QUOTA_BYTES='20000000000',LMFS_BATCH_TOKENS='4096',
               CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',LMFS_L40_SLOT=str(gpu),
               PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TZ='Asia/Shanghai')
    with (evidence/'check.log').open('x') as log:
        subprocess.run([str(py),'-B','-u',str(evidence/Path(accept).name),trial,str(evidence)],cwd=w,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with (evidence/'trace_summary.json').open('x') as out:
        subprocess.run([sys.executable,'-B',str(evidence/Path(checker).name),str(evidence)],cwd=w,env=env,stdout=out,check=True)
    (evidence/'exit').write_text('done 0\n')
    print('passed',trial,flush=True)
if __name__=='__main__':launch_model(int(sys.argv[1]),*sys.argv[2:])
