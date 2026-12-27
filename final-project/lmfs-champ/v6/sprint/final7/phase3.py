"""Use fixed MB weights for crossed code/poetry/visual checks. Additional calls stay in the same budgets."""
from pathlib import Path
import os,sys,subprocess,hashlib,fcntl,json,zipfile,shutil,time,datetime
from paired import D,Z,check,now,sha,ready,wait_job,log,F
from matrix import report
V='roles77'
PIN='a17f9abc5e2525434a9c12d95d43fb578d776cd535586414145c7e4d10cf2200'
CORE='arc,parallel,picture,cast,poem,riddle,facts,code,colors,exact'
ARMS={'selfreview':'review','cases':'cases','codepair':'review,cases',
      'tails':'tails','pict':'clues','word':'word','debias':'bias','detail':'detail',
      'confirm':'confirm','langroles':'tails,clues,word','allroles':'review,cases,tails,clues,word,confirm',
      'reference':'','prior':'review,objects,numeric,tails,clues,word,confirm'}
def prepare(stage=False):
    check()
    assert __debug__ and Path.cwd()==D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')
    p=Z/'worker74.py'
    assert sha(p)=='96f88fa82800607a79a6e5c1d226d53b02b82b539a476bdbff187ac89d236420'
    src=p.read_text().replace("'V74_','LMFS_'","'V74_','V75_','V76_','LMFS_'")
    src=src.replace('def now():',"""ARMS.update(review='V76_REVIEW',cases='V76_CASES',clues='V76_PICTURE',word='V76_RIDDLE',tails='V76_POEM',
            bias='V6_CAST_DEBIAS',detail='V76_CAST_DETAIL',confirm='V76_CAST_CONFIRM')
def now():""")
    dest=Z/'worker77.py'
    compile(src,'worker77.py','exec')
    if stage:
        if not dest.exists():
            with dest.open('x')as f:f.write(src)
        assert sha(Z/(V+'.zip'))==PIN
        if not (D/(V+'.zip')).exists():shutil.copyfile(Z/(V+'.zip'),D/(V+'.zip'))
        if not (D/V).exists():subprocess.run([sys.executable,'-B',str(dest),'stage',V,PIN],check=True)
    assert sha(D/(V+'.zip'))==PIN and dest.read_text()==src
    with zipfile.ZipFile(D/(V+'.zip'))as z:
        for k in z.namelist():assert z.read(k)==(D/V/k).read_bytes()
def trial(g,tag,model,flags,seed):
    assert g in (4,5)and seed in (6101,6102)and not (D/tag).exists()
    prepare();ready(g);check()
    assert (D/model/'approved.json').is_file()
    log('eval',tag,model,flags,seed,g)
    with (D/(tag+'.log')).open('x')as f:
        subprocess.run([sys.executable,'-B','-u','final7/worker77.py','run',str(g),tag,V,str(seed),flags,model],check=True,timeout=2000,stdout=f,stderr=subprocess.STDOUT)
    wait_job(tag,10)
    report(tag)
def queue(g):
    assert g in (4,5)
    with (Z/f'phase3_{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare();log('pending phase 2',g)
        while True:
            check()
            if now()>datetime.datetime(2026,12,25,6,30,tzinfo=F):raise TimeoutError('phase 2')
            p=Z/f'phase2_{g}.log'
            if p.read_text().strip().endswith('phase2 complete '+str(g)):break
            time.sleep(40)
        # Opposite execution order, one seed per physical card as in matrix72.
        keys=['reference','selfreview','cases','codepair','tails','pict','word','debias','detail','confirm','langroles','allroles','prior']
        for name in (keys if g==4 else [keys[0],*reversed(keys[1:])]):
            if (Z/'phase3.pause').exists() or now()>datetime.datetime(2026,12,25,8,0,tzinfo=F):return
            key='a' if g==4 else 'b'
            flags=CORE+(','+ARMS[name] if ARMS[name] else '')
            trial(g,'z7r'+name+'_'+key,'mb',flags,6101 if g==4 else 6102)
        log('phase3 complete',g)
def defaults():
    os.umask(0o077)
    os.environ.update(TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',SPRINT_SHARED='4',SPRINT_QUESTIONS='2',PYTHONDONTWRITEBYTECODE='1')
if __name__=='__main__':
    defaults()
    if sys.argv[1]=='stage':prepare(True);log('preflight done')
    else:queue(int(sys.argv[1]))
