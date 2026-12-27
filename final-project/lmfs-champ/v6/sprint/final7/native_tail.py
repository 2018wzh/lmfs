"""Complete planned pairs after the retention and layer trials. Never release a partially verified model."""
from native_compare import Z,D,log,now,F,defaults,check,sha,wait_job,stage,TESTS,ZOOM,CHECKS,TRAJ
import sys,os,subprocess,datetime,fcntl,time
def prepare_tail():
    stage()
    assert sha(Z/'native_models.py')=='b60c931e0d9ed5631fdd6cd98229322ebfba6bbd18288dc4f59216b57e4acb03'
    old=(Z/'native_models.py').read_text()
    assert old.count("'z7retainlow','vh71'")==1
    src=old.replace("'z7retainlow','vh71'","'z7retainlow','z7upper','z7lower','z7attn','vh71'")
    path=Z/'native_layers.py';compile(src,'native_layers.py','exec')
    if not path.exists():
        with path.open('x')as fp:fp.write(src)
    assert path.read_text()==src
def layers_done():
    p=Z/'native/layer.log'
    return p.exists()and any(line.startswith('layers complete ')for line in p.read_text().splitlines())
def run(g):
    assert g in (4,5)
    prepare_tail()
    from native_layers import run as launch
    key='a'if g==4 else'b'
    wait_job('z7yquarter_a'if g==4 else'z7ylow_b',1400)
    if g==4:
        while not layers_done():
            check()
            if now()>=datetime.datetime(2026,12,25,12,10,tzinfo=F):raise TimeoutError('layers incomplete')
            time.sleep(24)
    with (Z/'native'/f'compare{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tests=dict(TESTS)
        for k in ('upper','lower','attn'):tests[k]=('z7'+k,ZOOM+TRAJ)
        priority=['high','retain','low','upper','lower','attn','mbpick','mbfree','long','narrow','quality','off','mbplain']if g==4 else ['retain','mbpick','mbfree','upper','lower','attn','long','quality','narrow','off','mbplain']
        for name in priority:
            check()
            if now()>=datetime.datetime(2026,12,25,14,20,tzinfo=F):raise TimeoutError('tail study')
            model,flags=tests[name]
            if name in ('upper','lower','attn')and not (D/model/'approved.json').is_file():
                if layers_done():log('skipped',model);continue
                wait_job(model,2100)
            launch(g,'z7y'+name+'_'+key,model,flags,6101 if g==4 else 6102)
        log('comparisons complete',g)
if __name__=='__main__':
    defaults()
    if sys.argv[1]=='stage':prepare_tail();log('ready')
    else:run(int(sys.argv[1]))
