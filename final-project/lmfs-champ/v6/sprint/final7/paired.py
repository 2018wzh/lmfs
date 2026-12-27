"""Run one fixed combination of slot and seed against each approved BF16 export."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import sys, os, fcntl, json, subprocess, hashlib, time, shutil
D=Path(__file__).resolve().parent.parent
Z=D/'final7'
F=timezone(timedelta(hours=8))
def now():return datetime.now(F)
def check():
    assert now()<datetime(2026,12,25,18,tzinfo=F) and not (Z/'stop').exists() and not (D/'stop').exists()
def log(*a):print(now().isoformat(timespec='seconds'),*a,flush=True)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def checked_inputs():
    assert sha(D/'v71/worker.py')=='4685a8c45faa8c274b78d9ea33a12e5186dbdaf5ceac4bd844d944527a2605e9'
    assert sha(D/'flex71.zip')=='455430332e3856ec53b35ca2f78b58ff10e41c22833283dc3b967da0a3afbb03'
    frozen=json.loads((D/'vh71_a/recipe.json').read_bytes())
    assert frozen['model']=='vh71' and frozen['questions_in_flight']==2 and frozen['active_limit']==4
    for fn,sig in frozen['runtime'].items():
        if (D/'flex71'/fn).exists():assert sha(D/'flex71'/fn)==sig
    assert json.loads((D/'vh71_b/recipe.json').read_bytes())['settings']==frozen['settings']
    return frozen
def wait_job(job,seconds):
    until=time.monotonic()+seconds
    while not (D/job/'exit').exists():
        check()
        if time.monotonic()>until:raise TimeoutError(job)
        time.sleep(12)
    assert (D/job/'exit').read_text().startswith('done 0 '),job
def ready(g):
    sys.path.insert(0,str(D/'v71'))
    import worker
    for _ in range(80):
        check()
        if worker.idle(g):
            with (D.parent/f'slot-{g}.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:return
        time.sleep(12)
    raise TimeoutError('busy')
def launch(g,model):
    check()
    frozen=checked_inputs()
    tag=('z7mb' if model=='mb' else model)+('_a' if g==4 else '_b')
    seed=6101 if g==4 else 6102
    if model!='mb':wait_job(model,4200)
    assert (D/model/'approved.json').is_file()
    ready(g);check()
    log('start',tag)
    with (D/(tag+'.log')).open('x') as stream:
        subprocess.run([str(D.parent/'env/bin/python'),'-B','-u','v71/worker.py','run',str(g),tag,'flex71',str(seed),frozen['arms'],model],cwd=D,check=True,stdout=stream,stderr=subprocess.STDOUT,timeout=2100)
    wait_job(tag,5)
    r=json.loads((D/tag/'recipe.json').read_bytes())
    assert all(r[k]==frozen[k] for k in ('runtime','settings','questions_in_flight','active_limit','version','arms'))
    assert r['model']==model and r['seed']==seed
    log('complete',tag)
if __name__=='__main__':
    assert __debug__ and D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')
    os.umask(0o077)
    os.environ.update(TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',SPRINT_SHARED='4',SPRINT_QUESTIONS='2',PYTHONDONTWRITEBYTECODE='1')
    g=int(sys.argv[1]);assert g in (4,5)
    checked_inputs()
    with (Z/f'paired{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if g==5:wait_job('z7mb_b',2500)
        else:wait_job('z7vis',4600)
        for model in sys.argv[2:]:
            assert model in {'mb','z7ce','z7lang','z7vis'}
            launch(g,model)
        log('done')
