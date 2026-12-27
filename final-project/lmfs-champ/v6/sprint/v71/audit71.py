"""Prior and new decisions, aggregated without prompts, answers, tile content or raw activations."""
from pathlib import Path
import json,os,sys,statistics,math,hashlib
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
os.chdir(D.parent)
from collect import collect
def read(p):return json.loads(Path(p).read_bytes())
def comp(x,y):
    return dict(both=sum(a and b for a,b in zip(x,y)),rescued=sum(b and not a for a,b in zip(x,y)),
                regressed=sum(a and not b for a,b in zip(x,y)),neither=sum(not a and not b for a,b in zip(x,y)))
def annotate(old,new):
    assert len(old)==len(new)==392 and [x['id']for x in old]==[x['id']for x in new]
    c=defaultdict(Counter)
    for a,r in zip(old,new):
        k=r['kind'];d=r['diagnostics'];trace=d.get('v71',[])
        fast=r['fast_grade']=='correct';final=r['final_grade']=='correct';base=a['final_grade']=='correct'
        conditions=[k]
        for t in trace:
            e=t['event']
            if e=='flex_budget' and k=='math':
                conditions.extend(['math_mode_'+t['mode'],'math_why_'+t['reason']])
                assert len(t['slots'])==len(set(t['slots'])) and len(t['slots'])<=4
            elif e=='visual_result' and t['status']=='ok':
                conditions.append(k+'_view_ok')
                if k!='cast':
                    assert any(t['request']==q.get('request_id')for q in r['requests'])
            elif e=='arc_public_check' and t['changed']:conditions.append('arc_swapped')
            elif e=='exact_number':conditions.append('math_'+t['rule'])
        if any(x.get('finish_reason')=='length'for x in r['requests']):conditions.append(k+'_capped')
        for name in set(conditions):
            bucket=c[name]
            bucket.update(dict(n=1,fast=int(fast),final=int(final),prior=int(base),
                rescued=int(final and not fast),regressed=int(fast and not final),
                gained_vs_prior=int(final and not base),lost_vs_prior=int(base and not final),
                generation_tokens=sum(len(x.get('token_ids',())) for x in r['requests']),
                requests=len(r['requests']),prior_requests=len(a['requests'])))
    return c
def main():
    metrics=read('v71/paired.json')
    result={'scope':'Activity and outcome conditioned on actual decisions. Differences vs MB mix model and runtime changes. No causal estimate.'}
    for a,b in [('mb_tuning2','vh71_a'),('mb_tuning','vh71_b')]:
        ro,old=collect(a);rn,new=collect(b)
        assert rn['recipe']['model']=='vh71'
        groups=annotate(old,new)
        expected=metrics['runs'][b]['events']
        for k in ['picture','math','cast']:
            assert groups[k+'_view_ok']['n']==expected[k]['counts'].get('questions_with_view',0)
        assert all(0<=z['final']<=z['n'] and
                  z['final']==z['fast']+z['rescued']-z['regressed']==z['prior']+z['gained_vs_prior']-z['lost_vs_prior']
                  for z in groups.values() if z.get('n'))
        result[b]=dict(comparison=a,groups=groups)
    d=Path('../protocol_vh71_live_recheck')
    gate=read(d/'trace_summary.json')
    check=gate['match_summary']
    assert check['weights']==metrics['weight']
    logs=Path('..')/check['logdir']/'decision-traces'
    total=Counter();visual=Counter();modes=Counter();caps=Counter();events=Counter()
    for root in (logs,d/'peer-traces'):
        files=list(root.glob('trace-*.jsonl'))
        assert len(files)==3
        for f in files:
            rows=list(map(json.loads,f.open()))
            assert rows[-1]['complete'] and rows[-1]['dropped']==rows[-1]['unfinished_checks']==0
            observed=set()
            for row in rows:
                e=row['event'];events[e]+=1
                t=row.get('data',{})
                if e=='model_end' and t['status']=='ok':observed.add(t['request'])
                if e=='visual_view':visual[t['task']+'.'+t['status']]+=1
                if e=='visual_result':
                    if t.get('request') and t['status']=='ok':assert t['request'] in observed
                    visual[t['task']+'.'+t['status']]+=1
                if e=='flex_budget':
                    modes[t['task']+'.'+t['mode']]+=1
                    if t['task']=='math':caps.update(t['limits'])
                if e=='arc_public_check':total['arc_changed']+=int(t['changed'])
                if e=='exact_number':total['exact_numbers']+=1
    assert events['model_begin']==events['model_end']==gate['events']['model_end'] and events['sealed']==6
    result['practice']=dict(visual=visual,modes=modes,math_caps=caps,checks=total,requests=events['model_end'],
                            logged_decisions=gate['events']['submissions_with_decision'],seals=events['sealed'])
    with (D/'observations.json').open('x')as f:json.dump(result,f,indent=2)
    print(result['practice'])
if __name__=='__main__':main()
