"""Pre-declared mathematical tie controls with crossed seed/card confirmation."""
from pathlib import Path
import os,sys,subprocess,shutil,zipfile,datetime,time,json,fcntl
from phase3 import Z,D,defaults,log,ready,check,sha,now,F,wait_job,report,CORE
PIN='48b766904de269169ad8a541454b38805a5a6fb29632c444cf8fb51a6fd7b23e'
V='resolve80'
FLAGS=CORE+',numeric,objects,evidence,cases'
def stage(init=False):
    assert __debug__ and D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')==Path.cwd()
    assert sha(Z/'worker78.py')=='6dbc55b8376fe49310144cb0372f59eb37dad404bd50c67d88d1bf360376acc0'
    s=(Z/'worker78.py').read_text()
    assert s.count("'V78_','LMFS_'")==1 and s.count('def now():')==1
    s=s.replace("'V78_','LMFS_'","'V78_','V80_','LMFS_'").replace('def now():',"ARMS.update(ordered='V80_ORDER',recalc='V80_RECALC',both='V80_BOTH')\ndef now():")
    compile(s,'worker80.py','exec')
    w=Z/'worker80.py'
    if init:
        assert sha(Z/(V+'.zip'))==PIN
        if not w.exists():
            with w.open('x')as f:f.write(s)
        if not (D/(V+'.zip')).exists():shutil.copyfile(Z/(V+'.zip'),D/(V+'.zip'))
        if not (D/V).exists():subprocess.run([sys.executable,'-B',str(w),'stage',V,PIN],check=True)
    assert sha(D/(V+'.zip'))==PIN and w.read_text()==s
    with zipfile.ZipFile(D/(V+'.zip'))as z:
        for k in z.namelist():assert (D/V/k).read_bytes()==z.read(k)
def trial(g,tag,model,flags,seed):
    assert g in (4,5) and seed in (6101,6102) and model in ('mb','vh71','z7mid','z7pt','z7tests')
    assert not (D/tag).exists() and (D/model/'approved.json').is_file()
    stage();ready(g);check();log('start',tag,model,g,seed)
    with (D/(tag+'.log')).open('x')as f:
        subprocess.run([sys.executable,'-B','-u',str(Z/'worker80.py'),'run',str(g),tag,V,str(seed),flags,model],check=True,stdout=f,stderr=subprocess.STDOUT,timeout=2100)
    wait_job(tag,10);report(tag)
def queue(g):
    stage();assert g in (4,5)
    with (Z/f'phase80_{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('waiting for test study',g)
        while True:
            check()
            if (Z/f'teststudy{g}.log').read_text().strip().endswith('study complete '+str(g)):break
            if (Z/'case_deferred').exists() and (Z/f'confirm{g}.log').read_text().strip().endswith('confirmations done '+str(g)):break
            if now()>=datetime.datetime(2026,12,25,12,0,tzinfo=F):raise TimeoutError('previous queue')
            time.sleep(50)
        models=[('m','mb'),('v','vh71'),('p','z7mid')]
        order=['base','ordered','recalc','both']
        for label,m in models:
            if not (D/m/'approved.json').exists():continue
            for mode in (order if g==4 else [order[0],*reversed(order[1:])]):
                if (Z/'phase80.pause').exists()or now()>=datetime.datetime(2026,12,25,13,tzinfo=F):return
                flags=FLAGS+(''if mode=='base'else ','+mode)
                trial(g,'z7u'+label+mode+('_a'if g==4 else'_b'),m,flags,6101 if g==4 else 6102)
        log('all tiebreakers complete',g)
if __name__=='__main__':
    defaults()
    if sys.argv[1]=='stage':stage(True);log('preflight passed')
    else:queue(int(sys.argv[1]))
