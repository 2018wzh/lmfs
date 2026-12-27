"""Pretrained P305T as a negative control. Respect each idle streak and the device lease."""
from l40_trials import D,Z,ok,sha,now
from pathlib import Path
import json,fcntl,os,time,sys,subprocess,zipfile,shutil
def stage():
    assert D==Path('/sata/public/zhw/lmfs-v6/sprint7') and __debug__ and ok()
    assert sha(Z/'worker_src.py')=='4685a8c45faa8c274b78d9ea33a12e5186dbdaf5ceac4bd844d944527a2605e9'
    assert sha(Z/'native85.zip')=='ea4b147bcb005acd2637ab45d1efe5cd3daf4abbeb38cb8c068a1ecd4f3e6b9d'
    src=(Z/'worker_src.py').read_text().replace("HOUSE.name=='v71'","HOUSE.name=='final7'")
    src=src.replace("'V71_','LMFS_'","'V71_','V72_','V73_','V74_','V75_','V76_','V77_','V78_','V80_','V81_','V82_','LMFS_'")
    src=src.replace('def now():',"""ARMS.update(numeric='V74_NUMERIC',objects='V74_OBJECTS',cases='V76_CASES',evidence='V78_EVIDENCE',minimum='V74_MINIMUM',
                native='V82_ON',readview='V82_VIEW',ntext='V82_TEXT',wide='V82_WIDE',pick='V82_PICK')
def now():""")
    dest=Z/'worker_l85.py'
    if not dest.exists():
        with dest.open('x')as f:f.write(src)
    assert dest.read_text()==src
    import worker_l85 as w
    assert w.LOCAL and w.HOUSE==D
    if not (D/'native85.zip').exists():shutil.copyfile(Z/'native85.zip',D/'native85.zip')
    if not (D/'native85').exists():w.stage('native85',sha(Z/'native85.zip'))
    with zipfile.ZipFile(Z/'native85.zip')as z:
        for k in z.namelist():assert (D/'native85'/k).read_bytes()==z.read(k)
    return w
def run(g):
    assert g in (0,1)
    os.chdir(D)
    os.environ.update(TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',SPRINT_SHARED='4',SPRINT_QUESTIONS='2',PYTHONDONTWRITEBYTECODE='1')
    import worker_l85 as w
    assert w.LOCAL and w.HOUSE==D
    w.conf(g)
    assert (D/'local1b.log').read_text().strip().splitlines()[-1].startswith('done ')
    flags='arc,parallel,picture,cast,poem,riddle,facts,code,colors,exact,numeric,objects,evidence,cases,flex,images,minimum'
    seed=6101+g
    with (Z/f'local{g}.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for variant,options in [('off',''),('plain',',native,ntext,wide'),('free',',native,ntext,wide,readview'),('pick',',native,ntext,wide,readview,pick')]:
            for retry in range(3):
                if not ok()or(Z/'l85.stop').exists():return
                tag=f'z7l85_{variant}_{seed}_{retry}'
                status=D/tag/'exit'
                if not status.exists():
                    assert not (D/tag).exists() and not (D/(tag+'.log')).exists()
                    good=0
                    while good<5:
                        if not ok()or(Z/'l85.stop').exists():return
                        good=good+1 if w.idle(g)else 0
                        if good:print(now(),'idle',good,flush=True)
                        if good<5:time.sleep(30)
                    print(now(),'begin',tag,flush=True)
                    with (D/(tag+'.log')).open('x')as f:
                        subprocess.run([sys.executable,'-B','-u','final7/worker_l85.py','run',str(g),tag,'native85',str(seed),flags+options],stdout=f,stderr=subprocess.STDOUT,timeout=2300)
                if status.read_text().startswith('done 0 '):
                    a=json.load(open(D/tag/'report.json'))
                    assert len(a['metadata']['cancel_pressure'])==5
                    print(now(),'complete',tag,a['summary']['final_points'],flush=True);break
                text=(D/tag/'eval.log').read_text()
                assert 'Cancellation pressure test failed'in text and "'generation_token_delta': 0.0"in text and 'Dev submitted'not in text
                print(now(),'startup failed',tag,flush=True)
            else:raise RuntimeError('unstable host')
        print(now(),'done',flush=True)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='stage':stage()
    else:run(int(sys.argv[1]))
