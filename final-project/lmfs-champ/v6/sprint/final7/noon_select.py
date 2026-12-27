"""Deadline-aware release gate. One deployment, exact measured runner and no external registration."""
from pathlib import Path
import sys,json,subprocess,datetime,os,time
from paired import Z,D,F,now,log,sha
sys.path.insert(0,str(D))
from collect import collect
def hit(row):return row['final_grade']=='correct'
def pair_ok(tags,stable,ref):
    scores=[];lost=set()
    for i,tag in enumerate(tags):
        result=collect(tag)
        if not result:return False
        r,rows=result
        assert r['recipe']['seed']==6101+i%2
        x=r['summary']
        if x['http_400_count']or any(x['error_tag_counts'].get(k) for k in ('EMPTY_OUTPUT','BACKEND_ERROR','TIMEOUT')):return False
        if not all(t['final']for t in rows)or r['metadata']['peak_observed_gpu_mib']*1048576>=20000000000:return False
        scores.append(x['final_points'])
        lost.update(t['id']for t in rows if t['id']in stable and not hit(t))
    log('eligibility',tags,scores,len(lost))
    return not lost and all(s>ref[i%2]for i,s in enumerate(scores))
def main():
    assert D==Path.cwd() and __debug__
    from native_trials import detailed
    baseline=[collect(t)for t in ('mb_tuning2','mb_tuning')]
    stable=set.intersection(*[{t['id']for t in rows if hit(t)}for r,rows in baseline])
    ref=[r['summary']['final_points']for r,rows in baseline]
    assert len(stable)==244
    while not (D/'z7ymbpick_a/exit').exists()and now()<datetime.datetime(2026,12,25,11,43,30,tzinfo=F):
        time.sleep(4)
    primary='z7cproles'
    native=['z7ymbpick_a','z7ymbpick_b']
    if pair_ok(native,stable,ref):
        a=[detailed(t,False)for t in native]
        if all(x['counters'].get('pick_view',0)>0 and x['counters'].get('closed',0)>0 for x in a):primary='z7ymbpick'
    if primary=='z7cproles':
        assert pair_ok(['z7cproles_a','z7cproles_b','z7swapcproles_a','z7swapcproles_b'],stable,ref)
    tag=primary+'_a'
    trial='v7finalnoon'
    log('selected',tag,trial)
    with (Z/'selected_noon.json').open('x')as f:json.dump(dict(tag=tag,trial=trial,selected_at=now().isoformat()),f)
    assert now()<datetime.datetime(2026,12,25,11,44,tzinfo=F)
    assert sha(Z/'live2.py')=='3feaebc9125d91bcd56e5872c4c2b1e7fb8a9c0a3446be0a402ca5c939780880'
    # Do not run a grid search during the practice. The full gate is independently recomputed by live2.
    subprocess.run([sys.executable,'-B','-u',str(Z/'live2.py'),tag,trial,'4','rehearse'],cwd=D,check=True)
    log('practice and standalone archive complete')
if __name__=='__main__':os.umask(0o077);main()
