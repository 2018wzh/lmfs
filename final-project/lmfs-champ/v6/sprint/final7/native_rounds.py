"""Compare the native mechanism under matched weights, cancellation gates and 16 GiB profiles."""
from native_trials import D,Z,log,ready,now,F,wait_job,stage,defaults,check,sha,run,ZOOM,CHECKS,TRAJ
import fcntl,datetime,subprocess,os,sys,time,shutil,json
def await_first(g):
    end=time.monotonic()+4200
    while time.monotonic()<end:
        check()
        if (Z/'native/stop').exists():raise RuntimeError('stopped')
        text=(Z/'native'/f'first{g}.log').read_text()
        if text.strip().endswith('group finished '+str(g)):return
        if 'Traceback' in text:raise RuntimeError('previous group failed')
        time.sleep(18)
    raise TimeoutError('previous group')
def main(g):
    assert g in (4,5)and __debug__ and D==__import__('pathlib').Path.cwd()
    stage()
    with (Z/'native'/f'group2_{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        log('waiting',g)
        await_first(g)
        if g==4:
            assert sha(Z/'native_blend.py')=='c225de27a8372dfb73426bc4ac6148791f835a06300b83d33d2e9924c838a6e5'
            log('building three matched interpolations')
            with (Z/'native/blends.log').open('x')as logf:
                subprocess.run([sys.executable,'-B','-u','final7/native_blend.py','z7native2','z7native3','z7native4'],stdout=logf,stderr=subprocess.STDOUT,check=True,timeout=1600)
        key='a' if g==4 else'b'
        seed=6101 if g==4 else 6102
        options={
          'mbfree':('mb',ZOOM+TRAJ),'mbpick':('mb',ZOOM+TRAJ+',long,pick'),
          'half':('z7native2',ZOOM+TRAJ),'quarter':('z7native3',ZOOM+TRAJ),'high':('z7native4',ZOOM+TRAJ),
          'roles':('z7native',CHECKS+TRAJ+',tails,word,clues'),'select':('z7native',CHECKS+',native,readview'),
          'long':('z7native',ZOOM+TRAJ+',long'),
          'base':('mb',ZOOM),'mbplain':('mb',ZOOM+',native,ntext,wide')}
        names=(['half','quarter','high','mbfree','mbpick','roles','select','long','base','mbplain']if g==4
          else ['mbfree','half','high','quarter','roles','select','long','mbpick','mbplain','base'])
        for name in names:
            if (Z/'native/pause2').exists()or now()>datetime.datetime(2026,12,25,15,30,tzinfo=F):return
            model,flags=options[name]
            if model.startswith('z7native'):wait_job(model,2400)
            run(g,'z7n'+name+'_'+key,model,flags,seed)
        log('round2 complete',g)
if __name__=='__main__':defaults();main(int(sys.argv[1]))
