"""Bounded paired evaluation for native student reasoning and true in-turn image observations."""
import sys,json,os,time,zipfile,hashlib,subprocess,fcntl,shutil,datetime,collections,statistics
from pathlib import Path
from phase3 import Z,D,defaults,check,ready,now,F,sha,wait_job,log,CORE,report
V='native85'
PIN='ea4b147bcb005acd2637ab45d1efe5cd3daf4abbeb38cb8c068a1ecd4f3e6b9d'
CHECKS=CORE+',numeric,objects,evidence,cases'
ZOOM=CHECKS+',flex,images,minimum'
TRAJ=',native,readview,ntext,wide'
RUNS={
    'sview':('z7native',ZOOM+TRAJ),
    'splain':('z7native',ZOOM+',native,ntext,wide'),
    'soff':('z7native',ZOOM),
    'mview':('mb',ZOOM+TRAJ),
    'mpick':('mb',ZOOM+TRAJ+',pick,long'),
    'mplain':('mb',ZOOM+',native,ntext,wide'),
    'moff':('mb',ZOOM),
    'sfast':('z7native',CHECKS+TRAJ),
    'spick':('z7native',ZOOM+TRAJ+',pick'),
    'slong':('z7native',ZOOM+TRAJ+',long'),
    'squality':('z7native',CHECKS+TRAJ+',tails,word,clues'),
    'sactive':('z7native',CHECKS+',native,readview')}
def stage(init=False):
    assert __debug__ and Path.cwd()==D==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')
    w=Z/'worker81.py';assert sha(w)=='0f48b6beb35548d586caaf3496c54896c221da69191bf65c57c670973af14e05'
    text=w.read_text()
    assert text.count("'V81_','LMFS_'")==1
    text=text.replace("'V81_','LMFS_'","'V81_','V82_','V83_','V84_','V85_','LMFS_'")
    text=text.replace('def now():',"""ARMS.update(native='V82_ON',readview='V82_VIEW',ntext='V82_TEXT',wide='V82_WIDE',long='V82_LONG',pick='V82_PICK')
def now():""")
    compile(text,'worker85.py','exec')
    dest=Z/'worker85.py'
    if init:
        if not dest.exists():
            with dest.open('x')as f:f.write(text)
        if not(D/(V+'.zip')).exists():shutil.copyfile(Z/(V+'.zip'),D/(V+'.zip'))
        assert sha(D/(V+'.zip'))==PIN
        if not(D/V).exists():subprocess.run([sys.executable,'-B',str(dest),'stage',V,PIN],check=True)
    assert sha(D/(V+'.zip'))==PIN and dest.read_text()==text
    with zipfile.ZipFile(D/(V+'.zip'))as z:
        for k in z.namelist():assert z.read(k)==(D/V/k).read_bytes()
def detailed(tag,save=True):
    from collect import collect
    r,rows=collect(tag)
    c=collections.Counter();tasks=collections.defaultdict(collections.Counter);actions=collections.Counter()
    listing=[];errors=[]
    for row in rows:
        x=row['diagnostics']['z7']
        events=x['events']
        ev=lambda name:[e['fields'] for e in events if e['event']==name]
        disp={v['request']:v for v in ev('dispatch') if v.get('native')}
        resp={v['request']:v for v in ev('response')}
        requests={v.get('request_id'):v for v in row['requests'] if v.get('request_id')}
        calls={v['request']:v for v in ev('native_action')}
        resume={v['request']:v for v in ev('native_resume')}
        segments=ev('native_segment')
        decisions=ev('native_decision')
        if not segments:
            if disp:errors.append('unpaired_dispatch')
            continue
        assert len(segments)==1
        s=segments[0];k=row['kind'];t=tasks[k]
        state=s['state'];a=s.get('action')
        p=s.get('preview');q=s.get('continuation')
        completed=state=='closed'
        checked_view=False
        if a:actions[a]+=1
        if completed:
            assert s['thought_tokens']>0 and s['answer_tokens']>0
            last=q or p
            assert last in disp and last in requests and last in resp and disp[last]['native_open']
            out=requests[last];ids=out.get('token_ids',[])
            assert ids.count(248069)==1 and 248068 not in ids and ids.index(248069)>0 and ids.index(248069)<len(ids)-1
        if s.get('after_view'):
            assert a in 'ABCDEFGHI' and s['view_sha']!=s['original_sha'] and p!=q and completed
            assert p in calls and q in resume and resume[q]['prior']==p and resume[q]['template_open']
            assert calls[p]['prefix_preserved']and disp[p]['images']==1 and disp[q]['images']==2 and resume[q]['image_count']==2
            assert all(j in requests and j in resp for j in (p,q))
            assert requests[p]['finish_reason']=='stop' or s['policy']=='pick'
            if s['policy']=='free':assert '<zoom>'+a+'</zoom>'in requests[p]['text']
            checked_view=True
        if state.startswith('error'):errors.append(state)
        verdict=decisions[-1].get('decision')if decisions else 'none'
        counts=dict(attempt=1,closed=int(completed),model_request=int(bool(a)and a!='X'),skip=int(a=='X'),image_received=int(s['forwarded']),
                    view_closed=int(checked_view),free_view=int(checked_view and s['policy']=='free'),pick_view=int(checked_view and s['policy']=='pick'),
                    budget_stop=int(state in ('truncated','timeout','no_time')),answer_tokens=s['answer_tokens'],step_tokens=s['thought_tokens']if completed else 0,
                    native_tokens=sum(len(requests.get(j,{}).get('token_ids',[]))for j in disp),final_correct=int(row['final_grade']=='correct'))
        c.update(counts);t.update(counts)
        for col in ('state_'+state,'decision_'+verdict):c[col]+=1;t[col]+=1
        listing.append(dict(id=hashlib.sha256(('v7-final-result/'+row['id']).encode()).hexdigest()[:12],kind=k,
            policy=s['policy'],state=state,action=a,forwarded=s['forwarded'],closed_after_image=checked_view,
            think_tokens=s['thought_tokens']if completed else None,answer_tokens=s['answer_tokens'],limit=s['limit'],ms=s['milliseconds'],
            decision=verdict,first=row['fast_grade'],final=row['final_grade'],source=row['diagnostics'].get('final_source')))
    assert not errors,(tag,collections.Counter(errors))
    assert all(not x['diagnostics']['z7']['dropped']for x in rows)
    actual=r['recipe']['settings']
    if 'V82_ON'in actual:assert c['closed']>0
    else:assert c['attempt']==0
    a=dict(counters=c,tasks=tasks,actions=actions,rows=listing,tag=tag,weight=r['metadata']['model_checkpoint_hash'],score=r['summary']['final_points'])
    if save:
        with (Z/'native'/(tag+'.json')).open('x')as f:json.dump(a,f,indent=2)
    log('native',tag,round(a['score'],3),c['attempt'],c['closed'],c['free_view'],c['pick_view'])
    return a
def run(g,tag,model,flags,seed):
    stage();ready(g);check()
    assert model in ('mb','z7native','z7native2','z7native3','vh71','z7mid')and (D/model/'approved.json').is_file()
    assert not (D/tag).exists() and not (Z/'native/stop').exists() and seed in (6101,6102)
    log('native start',tag,g,seed,model,flags)
    with (D/(tag+'.log')).open('x')as stream:
        subprocess.run([sys.executable,'-B','-u','final7/worker85.py','run',str(g),tag,V,str(seed),flags,model],
            stdout=stream,stderr=subprocess.STDOUT,timeout=2450,check=True)
    wait_job(tag,5)
    report(tag)
    sys.path.insert(0,str(D))
    detailed(tag)
def main(g,option):
    assert g in (4,5)
    stage()
    with (Z/'native'/f'stream{g}.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if option=='first':
            prior='stu83'if g==4 else 'b832'
            log('waiting',prior)
            for n in range(170):
                if (Z/prior/'finish.json').exists():break
                time.sleep(6)
            assert (Z/prior/'finish.json').exists()
            order=['sview','splain','soff'] if g==4 else ['sview','soff','splain']
        else:order=option.split(',')
        key='a'if g==4 else'b'
        for name in order:
            assert name in RUNS
            if (Z/'native/pause').exists():return
            m,flags=RUNS[name]
            run(g,'z7n'+name+'_'+key,m,flags,6101 if g==4 else 6102)
        log('group finished',g)
if __name__=='__main__':
    defaults()
    if sys.argv[1]=='stage':stage(True);log('staged')
    elif sys.argv[1]=='stats':
        sys.path.insert(0,str(D))
        for label in sys.argv[2:]:detailed(label,False)
    else:main(int(sys.argv[1]),sys.argv[2])
