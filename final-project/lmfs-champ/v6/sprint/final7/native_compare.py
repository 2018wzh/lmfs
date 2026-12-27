"""Do not give closed-template controls credit for model-initiated image actions."""
from native_trials import D,Z,log,ready,now,F,wait_job,stage,defaults,check,sha,run,ZOOM,CHECKS,TRAJ
from pathlib import Path
import os,sys,fcntl,json,time,subprocess,datetime,shutil
def prepare():
    p=Z/'native_trials.py'
    assert sha(p)=='e9e5908867b95a42476bad749b4a7a73b317f4cf70c9b186ce2d1bf89eb8f8e9'
    assert sha(Z/'worker85.py')=='713892c6edd492a28373431969b23ebe1a214088758987f0ed272611a696117d'
    source=p.read_text()
    assert source.count("'z7native3','vh71'")==1
    source=source.replace("'z7native3','vh71'","'z7native3','z7native4','z7retain','z7retainlow','vh71'")
    dest=Z/'native_models.py'
    if not dest.exists():
        with dest.open('x')as f:f.write(source)
    assert dest.read_text()==source
    stage()
def waitflag(g):
    path=Z/'native'/('retention.log'if g==4 else 'fine83.log')
    log('await',str(path))
    while True:
        check()
        if now()>=datetime.datetime(2026,12,25,12,0,tzinfo=F):raise TimeoutError('prior')
        if path.is_file()and path.stat().st_size:
            if g==5 and (Z/'fine83/finish.json').exists():return
            if g==4 and (D/'z7retainlow/exit').exists()and (D/'z7retainlow/exit').read_text().startswith('done 0 '):return
        time.sleep(12)
TESTS={
  'half':('z7native2',ZOOM+TRAJ),
  'quarter':('z7native3',ZOOM+TRAJ),
  'high':('z7native4',ZOOM+TRAJ),
  'retain':('z7retain',ZOOM+TRAJ),
  'low':('z7retainlow',ZOOM+TRAJ),
  'mbfree':('mb',ZOOM+TRAJ),
  'mbpick':('mb',ZOOM+TRAJ+',pick,long'),
  'narrow':('z7native',CHECKS+',native,readview'),
  'long':('z7native',ZOOM+TRAJ+',long'),
  'quality':('z7native',CHECKS+TRAJ+',tails,word,clues'),
  'off':('mb',ZOOM),
  'mbplain':('mb',ZOOM+',native,ntext,wide')}
def execute(g,spec):
    assert g in (4,5)
    prepare()
    from native_models import run as launch
    with (Z/'native'/f'compare{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        names=list(TESTS)if g==4 else ['half','quarter','high','low','retain','mbpick','mbfree','long','narrow','quality','mbplain','off']
        if spec=='auto':waitflag(g)
        else:names=spec.split(',')
        for name in names:
            if (Z/'native/end_compare').exists()or now()>=datetime.datetime(2026,12,25,14,0,tzinfo=F):return
            key='a' if g==4 else'b';tag='z7y'+name+'_'+key
            model,flags=TESTS[name]
            if model!='mb':wait_job(model,2200)
            launch(g,tag,model,flags,6101 if g==4 else 6102)
        log('comparisons complete',g)
if __name__=='__main__':
    defaults()
    if sys.argv[1]=='stage':prepare();log('ready')
    else:execute(int(sys.argv[1]),sys.argv[2])
