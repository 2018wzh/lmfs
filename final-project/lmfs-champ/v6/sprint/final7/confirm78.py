"""Run independent extra numeric checks, then reverse slots on the combined policies."""
from phase3 import Z,D,log,now,F,sha,check,ready,wait_job,report,defaults,CORE
from pathlib import Path
import os,time,sys,subprocess,shutil,zipfile,datetime,json,fcntl
V='evidence78'
PIN='2b1712f6ecaad73b842115502dc661bfeb524d70c9740c4f8491a67c222ec7db'
def prepare(stage=False):
    assert __debug__ and Path.cwd()==D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')
    assert sha(Z/'worker77.py')=='89f8b46e3e0784ce16b84b8250961d6997f62fdf21b77cdcbf1270ffd7f19737'
    src=(Z/'worker77.py').read_text().replace("'V76_','LMFS_'","'V76_','V77_','V78_','LMFS_'").replace('def now():',"ARMS.update(evidence='V78_EVIDENCE')\ndef now():")
    compile(src,'worker78.py','exec')
    path=Z/'worker78.py'
    if stage:
        if not path.exists():
            with path.open('x')as f:f.write(src)
        assert sha(Z/(V+'.zip'))==PIN
        if not (D/(V+'.zip')).exists():shutil.copyfile(Z/(V+'.zip'),D/(V+'.zip'))
        if not (D/V).exists():subprocess.run([sys.executable,'-B',str(path),'stage',V,PIN],check=True)
    assert path.read_text()==src and sha(D/(V+'.zip'))==PIN
    with zipfile.ZipFile(D/(V+'.zip'))as z:
        for name in z.namelist():assert z.read(name)==(D/V/name).read_bytes()
def job(g,tag,model,flags,seed):
    assert g in (4,5) and seed in (6101,6102)
    prepare();ready(g);check()
    assert not(D/tag).exists()and(D/model/'approved.json').exists()
    log('validate',tag,g,model,flags,seed)
    with (D/(tag+'.log')).open('x')as f:
        subprocess.run([sys.executable,'-B','-u',str(Z/'worker78.py'),'run',str(g),tag,V,str(seed),flags,model],check=True,stdout=f,stderr=subprocess.STDOUT,timeout=2030)
    wait_job(tag,10);report(tag)
def reverse(g,name):
    key='b' if g==4 else'a'
    source='z7c'+name+'_'+key
    if name.startswith('mid')and not (D/'z7mid/approved.json').exists():return
    wait_job(source,5400)
    x=json.loads((D/source/'recipe.json').read_bytes())
    assert x['version']=='roles77'and x['slot']!=g and x['seed']==(6102 if g==4 else 6101)
    from phase3 import trial
    tag='z7swapc'+name+'_'+key
    trial(g,tag,x['model'],x['arms'],x['seed'])
    y=json.loads((D/tag/'recipe.json').read_bytes())
    assert x['settings']==y['settings']
    assert {p for p in set(x['runtime'])|set(y['runtime'])if x['runtime'].get(p)!=y['runtime'].get(p)}=={'serving/launch_vllm.py'}
def run(g):
    with (Z/f'confirm{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare();check();log('waiting for combinations',g)
        while not (Z/f'combine{g}.log').read_text().strip().endswith('combined complete '+str(g)):
            check()
            if now()>=datetime.datetime(2026,12,25,10,tzinfo=F):raise TimeoutError('combine')
            time.sleep(45)
        trials={'math':('mb',',numeric,evidence'),'objects':('mb',',numeric,objects,evidence'),
            'cases':('mb',',numeric,objects,evidence,cases'),'rapid':('mb',',numeric,objects,evidence,cases,flex,images,minimum,original'),
            'zoom':('mb',',numeric,objects,evidence,cases,flex,images,minimum'),'transfer':('z7pt',',numeric,objects,evidence,cases'),
            'joint':('vh71',',numeric,objects,evidence,cases')}
        key='a'if g==4 else'b'
        for name in list(trials) if g==4 else list(trials)[::-1]:
            if (Z/'confirm.pause').exists():return
            model,flags=trials[name]
            job(g,'z7e'+name+'_'+key,model,CORE+flags,6101 if g==4 else 6102)
        for name in ['qcase','pcase','pcheck','proles','pzoom','pfull','pcheck2','vp','pt','ptbase','mid','midbase']:
            if (Z/'confirm.pause').exists():return
            if now()>=datetime.datetime(2026,12,25,11,45,tzinfo=F):break
            reverse(g,name)
        log('confirmations done',g)
if __name__=='__main__':
    defaults()
    if sys.argv[1]=='stage':prepare(True);log('preflight complete')
    else:run(int(sys.argv[1]))
