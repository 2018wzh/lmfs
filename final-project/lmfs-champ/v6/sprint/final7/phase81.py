"""A small confirmation set after the tie-resolution experiments.
Keep full paired tests with identical treatment settings and hash-checked launchers.
"""
from phase3 import Z,D,ready,check,defaults,report,wait_job,sha,log,now,F,CORE
import sys,os,zipfile,subprocess,fcntl,datetime,json,shutil,time
from pathlib import Path
PINS={'worker78.py':'6dbc55b8376fe49310144cb0372f59eb37dad404bd50c67d88d1bf360376acc0',
      'worker80.py':'2c4d0ba69915832e085dd1b7f5bfa7c15920a7bb8380c0cd2a8892fb34186c4d'}
V='relations81';PIN='8f8c62a79eada666332e70431df5a47ff6d54be5831ae9c9b1e2f1afc67d417f'
BASE=CORE+',numeric,objects,evidence,cases'
DETAIL=',flex,images,minimum'
WORDS=',tails,clues,word'
def stage(init=False):
    assert __debug__ and D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')==Path.cwd()
    for n,h in PINS.items():assert sha(Z/n)==h
    s=(Z/'worker80.py').read_text()
    assert s.count("'V80_','LMFS_'")==1 and s.count('def now():')==1
    s=s.replace("'V80_','LMFS_'","'V80_','V81_','LMFS_'").replace('def now():',"ARMS.update(relation='V81_RELATION')\ndef now():")
    compile(s,'worker81.py','exec')
    w=Z/'worker81.py'
    if init:
        if not w.exists():
            with w.open('x')as f:f.write(s)
        assert sha(Z/(V+'.zip'))==PIN
        if not (D/(V+'.zip')).exists():shutil.copyfile(Z/(V+'.zip'),D/(V+'.zip'))
        if not (D/V).exists():subprocess.run([sys.executable,'-B',str(w),'stage',V,PIN],check=True)
    assert sha(D/(V+'.zip'))==PIN and w.read_text()==s
    with zipfile.ZipFile(D/(V+'.zip'))as z:
        for k in z.namelist():assert z.read(k)==(D/V/k).read_bytes()
def trial(g,tag,model,flags,seed):
    stage();ready(g);check()
    assert g in (4,5) and seed in (6101,6102) and model in ('mb','vh71','z7pt','z7mid','z7tests')
    assert not (D/tag).exists() and (D/model/'approved.json').is_file()
    log('start',tag,model,g,seed)
    with (D/(tag+'.log')).open('x')as f:
        subprocess.run([sys.executable,'-B','-u',str(Z/'worker81.py'),'run',str(g),tag,V,str(seed),flags,model],check=True,stdout=f,stderr=subprocess.STDOUT,timeout=2050)
    wait_job(tag,10);report(tag)
def cross(g,source,tag):
    x=json.loads((D/source/'recipe.json').read_bytes())
    assert x['slot']!=g and x['seed']==(6102 if g==4 else 6101)
    if x['version']=='evidence78':
        from confirm78 import job as runner
    elif x['version']=='resolve80':
        from phase80 import trial as runner
    elif x['version']=='roles77':
        from phase3 import trial as runner
    elif x['version']==V:runner=trial
    else:raise ValueError(x['version'])
    runner(g,tag,x['model'],x['arms'],x['seed'])
    y=json.loads((D/tag/'recipe.json').read_bytes())
    assert x['settings']==y['settings']
    diff={k for k in set(x['runtime'])|set(y['runtime'])if x['runtime'].get(k)!=y['runtime'].get(k)}
    assert diff=={'serving/launch_vllm.py'}
def run(g):
    assert g in (4,5)
    stage()
    with (Z/f'phase81_{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('waiting for tie controls',g)
        while not (Z/f'phase80_{g}.log').read_text().strip().endswith('all tiebreakers complete '+str(g)):
            check()
            if now()>=datetime.datetime(2026,12,25,13,tzinfo=F):raise TimeoutError('tie study')
            time.sleep(50)
        reverse='b' if g==4 else 'a'
        cross(g,'z7ezoom_'+reverse,'z7swapezoom_'+reverse)
        key='a'if g==4 else'b'
        options={'plain':'','relation':',relation','detail':DETAIL+',relation','read':WORDS+',relation',
                 'short':',relation,tails','all':DETAIL+WORDS+',relation',
                 'min':DETAIL+',relation,tails','confirm':',relation,both'}
        for name in (list(options) if g==4 else list(options)[::-1]):
            if (Z/'phase81.pause').exists()or now()>=datetime.datetime(2026,12,25,14,tzinfo=F):return
            trial(g,'z7j'+name+'_'+key,'mb',BASE+options[name],6101 if g==4 else 6102)
        log('relations complete',g)
if __name__=='__main__':
    defaults()
    if sys.argv[1]=='stage':stage(True);log('preflight passed')
    else:run(int(sys.argv[1]))
