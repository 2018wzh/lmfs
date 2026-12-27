"""Post-hoc comparisons of returned evidence. No grading data or traces used at inference."""
from pathlib import Path
import json,sys,os,math,statistics
from collections import Counter, defaultdict
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
os.chdir(D.parent)
from collect import collect
def route(d):
    g=d['diagnostics']
    events=g.get('v71',[])
    f=next((z for z in events if z['event']=='flex_budget' and z['task']=='math'),{})
    v=g.get('verify',{}).get('meta') or {}
    r=next((z for z in events if z['event']=='visual_result' and z['status']=='ok'),None)
    req=d['requests']
    augmented=any(e['event']=='visual_view'and e['status']=='prepared'for e in events)
    focus=bool(r and r.get('request') and any(a.get('request_id')==r['request']for a in req))
    input_view=focus if d['kind']!='cast' else bool(r)
    assert not r or input_view
    if r:assert augmented
    if f:assert f['received']==sum(x.get('stage')=='calc' for x in req)
    grps=v.get('clusters',[]) if d['kind']=='math' else []
    group_size=[t['distinct_asts'] for t in grps]
    zoom_vote=bool(input_view and any('CALC2' in t['sources']for t in grps))
    return dict(fast=d['fast_grade'],final=d['final_grade'],first_ms=round(d['fast_ms']),final_ms=round(d['final_ms']),
                source=g.get('final_source'),changed=d['final']!=d['fast'],decision=v.get('verify_decision'),
                mode=f.get('mode'),reason=f.get('reason'),caps=f.get('limits'),input_view=input_view,
                zoom_in_cluster=zoom_vote,group_size=group_size,requests=len(req),
                exact=sum(e['event']=='exact_number'for e in events),cut=sum(z.get('finish_reason')=='length'for z in req))
def run():
    ds={}
    for name in ('mb_tuning2','mb_tuning','vh71_a','vh71_b'):
        r,z=collect(name)
        assert r['summary']['http_400_count']==0 and r['summary']['total']==448
        ds[name]={a['id']:dict(kind=a['kind'],**route(a))for a in z}
    def hit(n,i):return ds[n][i]['final']=='correct'
    out={'scope':'Aggregate and anonymous decision comparisons for frozen local Dev. No prompts, answers, raw output, images, or weights.'}
    traces={};obs={}
    for old,new in [('mb_tuning2','vh71_a'),('mb_tuning','vh71_b')]:
        stats=defaultdict(Counter)
        assert ds[old].keys()==ds[new].keys()
        for i,t in ds[new].items():
            k=t['kind'];p=ds[old][i]
            assert p['kind']==k
            dif=int(hit(new,i))-int(hit(old,i))
            if k=='math' or dif:
                tr=traces.setdefault(i,{'kind':k})
                tr[new]=t;tr[old]=p
            if k=='math':
                for key in ['all',t['mode'],t['reason']]:
                    stats[str(key)].update(dict(n=1,hit=int(hit(new,i)),regressed=int(dif<0),rescued=int(dif>0),
                    cut=t['cut'],prior_cut=p['cut'],view_ok=int(t['input_view']),view_vote=int(t['zoom_in_cluster'])))
        obs[new]=stats
    out['math']=obs
    out['changed_or_math']=traces
    out['stable_lost']=[i for i in ds['mb_tuning'] if hit('mb_tuning',i) and hit('mb_tuning2',i)and
                        not (hit('vh71_a',i)and hit('vh71_b',i))]
    out['stable_gained']=[i for i in ds['mb_tuning'] if not (hit('mb_tuning',i) or hit('mb_tuning2',i))and
                        hit('vh71_a',i) and hit('vh71_b',i)]
    with (D/'regressions.json').open('x')as fp:json.dump(out,fp,indent=2)
    print('math',obs['vh71_a']['all'],obs['vh71_b']['all'])
    print(out['stable_lost'],out['stable_gained'])
if __name__=='__main__':run()
