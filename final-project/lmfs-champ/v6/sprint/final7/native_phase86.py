"""Optional structured actions and unconstrained requests: do not combine their event counters."""
from native_compare import D,Z,now,F,log,defaults,ready,wait_job,check,sha,ZOOM,CHECKS,TRAJ
from pathlib import Path
import os,sys,datetime,json,subprocess,fcntl,hashlib,zipfile,shutil,time
P='14325e6d1044411944cfb501f3ae18b25cec1e03aef39be18aee5d15878a3184'
V='native86'
def put(path,s):
    compile(s,path.name,'exec')
    if not path.exists():
        with path.open('x')as f:f.write(s)
    assert path.read_text()==s
def prep(init=False):
    assert Path.cwd()==D and __debug__
    assert sha(Z/'worker85.py')=='713892c6edd492a28373431969b23ebe1a214088758987f0ed272611a696117d'
    worker=(Z/'worker85.py').read_text().replace("'V82_','LMFS_'","'V82_','V86_','LMFS_'")
    worker=worker.replace('def now():',"ARMS.update(schema='V86_STRUCT',ask='V86_ASK',patient='V86_PATIENT',onlymath='V86_MATH')\ndef now():")
    put(Z/'worker86.py',worker)
    if init:
        if not(D/(V+'.zip')).exists():shutil.copyfile(Z/(V+'.zip'),D/(V+'.zip'))
        if not(D/V).exists():subprocess.run([sys.executable,'-B',str(Z/'worker86.py'),'stage',V,P],check=True)
    assert sha(D/(V+'.zip'))==P
    with zipfile.ZipFile(D/(V+'.zip'))as z:
        for k in z.namelist():assert z.read(k)==(D/V/k).read_bytes()
    # The verifier retains separate policy names. A grammar-assisted action is not free text.
    src=(Z/'native_layers.py').read_text()
    assert sha(Z/'native_layers.py')=='9f2986e16c3a303f50d973093902b992069afc29f947cd7435adce9f6da518f2'
    src=src[src.index('def detailed('):src.index('def run(g,tag,model,flags,seed):')]
    src='from phase3 import D,Z,log\nimport collections,sys,json\nsys.path.insert(0,str(D))\n'+src
    src=src.replace("if s['policy']=='free':assert","if s['policy']in ('free','request','schema'):assert")
    src=src.replace("free_view=int(checked_view and s['policy']=='free')","schema_view=int(checked_view and s['policy']=='schema'),free_view=int(checked_view and s['policy']in ('free','request'))")
    src=src.replace("if 'V82_ON'in actual:assert c['closed']>0","if 'V82_ON'in actual:assert c['attempt']>0")
    put(Z/'detail86.py',src)
def trial(g,tag,model,flags,seed):
    from matrix import report
    from detail86 import detailed
    ready(g);check()
    assert g in (4,5)and __debug__ and seed in (6101,6102)
    assert not(D/tag).exists() and (D/model/'approved.json').exists()and not (Z/'native/stop').exists()
    log('trial',tag,g,model,seed,flags)
    with (D/(tag+'.log')).open('x')as f:
        subprocess.run([sys.executable,'-B','-u','final7/worker86.py','run',str(g),tag,V,str(seed),flags,model],check=True,timeout=2300,stdout=f,stderr=subprocess.STDOUT)
    wait_job(tag,10);report(tag)
    detailed(tag)
def queue(g):
    assert g in (4,5)
    prep()
    with (Z/'native'/f'phase86_{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('wait for causal controls',g)
        while True:
            check()
            if (Z/'native'/f'intervention{g}.log').read_text().strip().endswith('intervention done '+str(g)):break
            if now()>=datetime.datetime(2026,12,25,15,0,tzinfo=F):raise TimeoutError('intervention')
            time.sleep(45)
        subject=',native,readview'
        wide=subject+',wide'
        alternatives={
            'prompt':('mb',ZOOM+wide+',ask,patient'),
            'schema':('mb',ZOOM+wide+',schema,patient'),
            'guided':('mb',CHECKS+subject+',pick,patient'),
            'long':('mb',CHECKS+wide+',ask,patient,tails,word,clues'),
            'light':('z7native3',ZOOM+wide+',ask,patient'),
            'lstruct':('z7native3',ZOOM+wide+',schema,patient'),
            'half':('z7native2',ZOOM+wide+',patient'),
            'halfplain':('z7native2',CHECKS+wide+',patient'),
            'infocus':('z7native',ZOOM+wide+',patient'),
            'upper':('z7upper',ZOOM+wide+',patient'),
            'attn':('z7attn',ZOOM+wide+',patient'),
            'retain':('z7retainlow',ZOOM+wide+',patient'),
            'joint':('z7retainlow',CHECKS+wide+',patient,tails,word,clues'),
            'urgent':('mb',ZOOM+subject+',pick,onlymath,patient'),
        }
        order=list(alternatives)
        if g==5:order=order[6:]+order[:6]
        for name in order:
            if (Z/'native/pause86').exists()or now()>=datetime.datetime(2026,12,25,16,0,tzinfo=F):return
            model,flags=alternatives[name]
            if not (D/model/'approved.json').is_file():log('missing',model);continue
            trial(g,'z7i'+name+('_a'if g==4 else '_b'),model,flags,6101 if g==4 else 6102)
        log('complete',g)
if __name__=='__main__':
    defaults()
    if sys.argv[1]=='stage':prep(True);log('ready')
    else:queue(int(sys.argv[1]))
