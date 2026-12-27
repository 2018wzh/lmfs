"""Redacted per-task aggregates from immutable, already graded local Dev 28 runs only."""
import json,time,statistics,random,math,hashlib,sys,os
from pathlib import Path
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
os.chdir(D.parent)
sys.path.insert(0,str(D.parent))
from collect import collect,compare
from paired_timing import timing
pairs=[('mb_tuning2','vh71_a'),('mb_tuning','vh71_b')]
W='3064e7f22a0dbbb5a3beab3d0ca8a6f04f1f5c5cf36f5231a1a7f21b5fa77ca5'
def events(items):
    buckets={}
    for k in ('math','picture','cast','code','arc'):
        group=[r for r in items if r['kind']==k];assert len(group)==56
        c=Counter();modes=Counter();limits=Counter();sources=Counter()
        for row in group:
            audit=row['diagnostics'].get('v71',[])
            views=[x for x in audit if x['event']=='visual_result' and x['status']=='ok']
            if views:
                c['questions_with_view']+=1
                c['questions_with_view_scored']+=int(row['final_grade']=='correct')
                c['view_changed_final']+=int(row['fast']!=row['final'])
                c['view_answer_rescued']+=int(row['fast_grade']!='correct' and row['final_grade']=='correct')
                c['view_answer_regressed']+=int(row['fast_grade']=='correct' and row['final_grade']!='correct')
            for e in audit:
                t=e['event']; c[t]+=1
                if t=='flex_budget':
                    modes[e['mode']]+=1
                    if 'reason'in e:c[e['reason']]+=1
                    if 'received' in e:c['collected']+=e['received']
                    if 'slots'in e:c['scheduled']+=len(e['slots'])
                    limits.update(e.get('limits',[]))
                elif t=='visual_view':
                    c[e['status']]+=1
                    if 'layout' in e:c[e['layout']]+=1
                elif t=='visual_result':c['view_'+e['status']]+=1
                elif t=='arc_public_check' and e['changed']:
                    c['color_changed']+=1
                    c['color_hit']+=int(row['final_grade']=='correct')
                elif t=='exact_number':c[e['rule']]+=1
            sources.update([row['diagnostics'].get('final_source','none')])
        buckets[k]=dict(counts=c,modes=modes,budgets=limits,sources=sources,
            token_caps=Counter(z['max_tokens'] for r in group for z in r['requests']if 'token_ids'in z),
            capped=sum(z.get('finish_reason')=='length' for r in group for z in r['requests']))
    return buckets
def main():
    data={};diff={};gaps=defaultdict(list);stable=[];prior=[];revised=[]
    for ref,new in pairs:
        a=collect(ref);b=collect(new)
        assert a and b
        for key,(r,rows) in [(ref,a),(new,b)]:
            data[key]=timing((r,rows))
            if key==new:data[key]['events']=events(rows)
        assert b[0]['recipe']['version']=='flex71' and b[0]['recipe']['model']=='vh71'
        assert b[0]['recipe']['settings']==dict(a[0]['recipe']['settings'],V71_FLEX='1',V71_IMAGES='1',V71_EXACT='1',V71_ARC_CHECK='1')
        assert data[new]['questions']==data[ref]['questions']==2 and data[new]['profile']==data[ref]['profile']
        assert data[new]['seed']==data[ref]['seed']
        diff[new]=compare(a,b)
        for name,passage in b[0]['by_bank'].items():gaps[name].append(passage-a[0]['by_bank'][name])
        prior.append({x['id']:x['kind']for x in a[1]if x['final_grade']=='correct'})
        revised.append({x['id']:x['kind']for x in b[1]if x['final_grade']=='correct'})
    original=set.intersection(*(set(x)for x in prior))
    union=set.union(*(set(x)for x in revised))
    retained=set.intersection(*(set(x)for x in revised))
    known=set.union(*(set(x)for x in prior))
    stable=dict(new_in_both=Counter(revised[0][i]for i in retained-known),lost_both=Counter(prior[0][i]for i in original-union),
                stable_retained=len(retained&original),prior_stable=len(original),
                lost_any=Counter(prior[0][i]for i in original-retained))
    raw=[statistics.mean(v)for v in gaps.values()]
    assert len(raw)==28 and all(len(v)==2 for v in gaps.values())
    rng=random.Random(1225)
    many=sorted(statistics.mean(rng.choices(raw,k=28))for _ in range(10000))
    out=dict(scope='Frozen Dev 28, repeated seeds paired by bank. Combined intervention. No independent test or isolated causal effect.',
       weight=W,baseline=statistics.mean(data[x]['score']for x,y in pairs),candidate=statistics.mean(data[y]['score']for x,y in pairs),
       mean_delta=statistics.mean(raw),paired95=[many[249],many[9749]],improved=sum(x>0 for x in raw),declined=sum(x<0 for x in raw),
       stability=stable,by_seed=diff,runs=data)
    exp=json.loads(Path('vh71/approved.json').read_text())
    assert exp['weight']==W and exp['clean'] and exp['argmax_rate']==1
    assert data['vh71_a']['weight']==data['vh71_b']['weight']
    with (D/'paired.json').open('x') as fp:json.dump(out,fp,indent=2)
    print(out['baseline'],out['candidate'],out['paired95'],stable)
    for r in ('vh71_a','vh71_b'):print(r,data[r]['events']['math']['modes'])
if __name__=='__main__':main()
