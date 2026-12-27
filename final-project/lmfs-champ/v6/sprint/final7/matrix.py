"""Physical slots 4/5 only. Run full, immutable Dev 28 trials after the hidden-loss comparison."""
from pathlib import Path
from datetime import datetime
import json,sys,os,time,hashlib,subprocess,fcntl,zipfile,shutil
import paired
from paired import D,Z,log,check,sha,wait_job,ready,checked_inputs
S='0bf01dd0a78570773a59df411f14a970664d82eadc23d05ae051d84bf3aa510e'
def prepare():
    checked_inputs()
    assert sha(Z/'matrix72.zip')==S
    path=Z/'worker72.py'
    raw=(D/'v71/worker.py').read_text()
    for old,new in [
        ("HOUSE.name=='v71'","HOUSE.name=='final7'"),
        ("'V71_','LMFS_'","'V71_','V72_','LMFS_'"),
        ("def now():","ARMS.update(fixed='V72_FIXED',original='V72_ORIGINAL')\ndef now():"),
        ("2026,12,25,21,0","2026,12,25,18,0"),
        ("    cfg=dict(OPTIONS)","    assert not LOCAL and not (HOUSE/'final7/stop').exists()\n    cfg=dict(OPTIONS)")]:
        assert raw.count(old)==1,old
        raw=raw.replace(old,new)
    compile(raw,'worker72.py','exec')
    if path.exists():assert raw==path.read_text()
    else:
        with path.open('x')as f:f.write(raw)
    if not (D/'matrix72.zip').exists():shutil.copyfile(Z/'matrix72.zip',D/'matrix72.zip')
    assert sha(D/'matrix72.zip')==S
    if not (D/'matrix72').exists():
        subprocess.run([sys.executable,'-B',str(path),'stage','matrix72',S],cwd=D,check=True)
    verify_input()
    log('ready',sha(path))
def verify_input():
    assert sha(D/'matrix72.zip')==S
    with zipfile.ZipFile(D/'matrix72.zip')as z:
        for p in z.namelist():assert (D/'matrix72'/p).read_bytes()==z.read(p)
    assert sha(D/'probe_inputs.tgz')=='61cb61121c50b88a98404ba6039b23a8780e185707ea208e452981bb78e5ce6f'
def report(tag):
    sys.path.insert(0,str(D))
    import collect
    r,rows=collect.collect(tag)
    events=links=sent=math=zooms=0
    for v in rows:
        x=v['diagnostics']['z7']
        assert not x['dropped']
        events+=len(x['events'])
        by=lambda name:[w['fields']for w in x['events']if w['event']==name]
        assert len(by('final_decision'))==1
        requests=by('dispatch')
        assert len({row['request']for row in requests})==len(requests)
        sent+=len(requests)
        if v['kind']=='math':
            math+=1
            meta={row['request']:row for row in requests}
            for link in by('calc_link'):
                if link['request'] not in meta:continue
                assert meta[link['request']]['prompt_sha']==link['prompt_sha']
                links+=1
                zooms+=int(link['view']=='zoom')
    assert math==56 and links>50
    out=dict(samples=len(rows),events=events,math=math,linked=links,sent=sent,zooms=zooms,points=r['summary']['final_points'])
    with (Z/(tag+'.coverage.json')).open('x')as f:json.dump(out,f)
    log(tag,out)
def run(g,model,arm,seed,tag):
    check();verify_input()
    arms=checked_inputs()['arms']+{'df':',original','dz':'','ff':',fixed,original','fz':',fixed'}[arm]
    assert model in ('vh71','mb','z7ce','z7lang','z7vis')
    ready(g);check()
    log('starting',tag,arm,seed,g)
    with (D/(tag+'.log')).open('x')as logf:
        subprocess.run([sys.executable,'-B','-u','final7/worker72.py','run',str(g),tag,'matrix72',str(seed),arms,model],cwd=D,check=True,stdout=logf,stderr=subprocess.STDOUT,timeout=2100)
    wait_job(tag,4)
    report(tag)
def queue(g):
    assert g in (4,5) and D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')
    key='a' if g==4 else 'b'
    with (Z/f'cross_{key}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check();verify_input()
        log('waiting',key)
        wait_job('z7vis_'+key,7600)
        # Reverse execution order on the second slot to distribute elapsed-time drift.
        order=['ff','dz','df','fz']
        for k in (order if g==4 else reversed(order)):
            run(g,'vh71',k,6101 if g==4 else 6102,'z7'+k+'_'+key)
        log('done',key)
if __name__=='__main__':
    os.umask(0o077)
    os.environ.update(TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',SPRINT_SHARED='4',SPRINT_QUESTIONS='2',PYTHONDONTWRITEBYTECODE='1')
    assert Path.cwd()==D and __debug__
    if sys.argv[1]=='stage':prepare()
    elif sys.argv[1]=='check':report(sys.argv[2])
    else:queue(int(sys.argv[1]))
