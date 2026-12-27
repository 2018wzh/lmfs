"""Opportunistic 0 only. Compare the same training-free checks on the older student."""
from pathlib import Path
from datetime import datetime,timedelta,timezone
import json,os,sys,hashlib,time,subprocess,shutil,fcntl,zipfile
Z=Path(__file__).resolve().parent
D=Z.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
T=timezone(timedelta(hours=8))
def now():return datetime.now(T)
def ok():return now()<datetime(2026,12,25,17,tzinfo=T) and not any((d/'stop').exists()for d in (Z,D))
def prepare():
    assert __debug__ and D==Path('/sata/public/zhw/lmfs-v6/sprint7') and ok()
    assert sha(Z/'anchor73.zip')=='fef4a0ad0dd30398dbf192462a30212e0526bced813d703807b78d36199dc463'
    assert sha(Z/'worker_src.py')=='4685a8c45faa8c274b78d9ea33a12e5186dbdaf5ceac4bd844d944527a2605e9'
    src=(Z/'worker_src.py').read_text().replace("HOUSE.name=='v71'","HOUSE.name=='final7'").replace("2026,12,25,21,0","2026,12,25,17,0").replace("'V71_','LMFS_'","'V71_','V72_','V73_','LMFS_'")
    if not (Z/'worker_l.py').exists():
        with (Z/'worker_l.py').open('x')as f:f.write(src)
    assert (Z/'worker_l.py').read_text()==src
    import worker_l as w
    assert w.LOCAL and w.idle and w.HOUSE==D
    w.conf(0)
    if not(D/'anchor73.zip').exists():shutil.copyfile(Z/'anchor73.zip',D/'anchor73.zip')
    if not(D/'anchor73').exists():w.stage('anchor73',sha(Z/'anchor73.zip'))
    with zipfile.ZipFile(Z/'anchor73.zip')as z:
        for f in z.namelist():assert (D/'anchor73'/f).read_bytes()==z.read(f)
    print(now(),'preflight ok',flush=True)
    return w
def main():
    os.umask(0o077);os.chdir(D)
    os.environ.update(TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',SPRINT_SHARED='4',SPRINT_QUESTIONS='2',PYTHONDONTWRITEBYTECODE='1')
    w=prepare()
    base='arc,parallel,picture,cast,poem,riddle,facts,code,colors,exact'
    with (Z/'local0.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for key,seed,suffix in [('safe',6101,''),('zoom',6102,',flex,images'),('zoom',6101,',flex,images'),('safe',6102,'')]:
            tag='z7p_'+key+'_'+str(seed)
            if (D/tag/'exit').exists()and (D/tag/'exit').read_text().startswith('done 0 '):continue
            assert not (D/tag).exists() and not (D/(tag+'.log')).exists()
            idle=0
            while ok()and idle<5:
                idle=idle+1 if w.idle(0)else 0
                if idle:print(now(),'idle',idle,flush=True)
                if idle<5:time.sleep(30)
            if not ok()or idle<5:return
            print(now(),'start',tag,flush=True)
            with (D/(tag+'.log')).open('x')as log:
                subprocess.run([sys.executable,'-B','-u','final7/worker_l.py','run','0',tag,'anchor73',str(seed),base+suffix],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=2400)
            assert (D/tag/'exit').read_text().startswith('done 0 ')
            r=json.loads((D/tag/'report.json').read_bytes())
            assert r['recipe']['slot']==0 and r['recipe']['model']=='candidate_v6_p305t_trace2'
            print(now(),'complete',tag,r['summary']['final_points'],flush=True)
    print(now(),'all complete',flush=True)
if __name__=='__main__':main()
