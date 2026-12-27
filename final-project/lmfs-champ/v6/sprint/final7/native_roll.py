"""Audit native activations and publish only their categorical counters and aggregate changes."""
from pathlib import Path
import json,collections,statistics,hashlib,sys,os,math
import rank
from rank import collect,ident,D,Z,hit
from rollup import family
def analyze(tag):
    p=Z/'native'/(tag+'.json')
    state=json.loads(p.read_bytes());r,rows=collect(tag)
    stats=state['counters']
    c=collections.Counter();raw_sandbox=collections.Counter()
    per_kind=collections.defaultdict(collections.Counter)
    for row in rows:
        ev=row['diagnostics']['z7']['events']
        by=lambda e:[x['fields']for x in ev if x['event']==e]
        n=by('native_segment')
        if not n:continue
        assert len(n)==1
        s=n[0];k=row['kind'];links=[s.get('preview'),s.get('continuation')]
        dispatch={t['request']:t for t in by('dispatch')if t.get('native')}
        ans=[t for t in row['requests']if t.get('request_id')in dispatch]
        final_id=s['continuation'] or s['preview']
        last=next((t for t in ans if t['request_id']==final_id),{})
        matches=next(iter(by('native_decision')),{}).get('decision')
        good=s['state']=='closed'
        if good:
            assert len(last['token_ids'])>2 and last['token_ids'].count(248069)==1 and last['finish_reason']=='stop'
            assert '<|im_start|>'not in last['text']
        if s['after_view']:
            assert s['action']in 'ABCDEFGHI'and s['forwarded']and good
            assert all(t in dispatch for t in links)
            assert s['view_sha']!=s['original_sha']and dispatch[links[1]]['images']==2
            primary=next(x for x in ans if x.get('request_id')==links[0])
            if s['policy']=='free':assert '<zoom>'+s['action']+'</zoom>'in primary['text']
        count=collections.Counter(dict(attempt=1,closed=int(good),view=int(s['after_view']),capped=int(last.get('finish_reason')=='length'),
            skipped=int(s.get('action')=='X'),returned=len(ans),tokens=sum(len(o['token_ids'])for o in ans),proposed=int(matches=='new_proposal'),
            rejected=int(not good),overrode=int(matches in ('selected','only_valid')),fast_to_correct=int(not row['fast_grade']=='correct'and hit(row)),fast_to_wrong=int(row['fast_grade']=='correct'and not hit(row))))
        per_kind[k].update(count);c.update(count)
        raw_sandbox[s['state']]+=1
    assert c['attempt']==stats.get('attempt',0)and c['closed']==stats.get('closed',0)and c['view']==stats.get('view_closed',0)
    return dict(score=state['score'],recipe=r['recipe']['settings'],slot=r['recipe']['slot'],seed=r['recipe']['seed'],model=r['recipe']['model'],
         summary=c,by_kind=per_kind,termination=raw_sandbox,actions=state['actions'],free=stats.get('free_view',0),pick=stats.get('pick_view',0),
         elapsed=r['metadata']['total_seconds'],peak=r['metadata']['peak_observed_gpu_mib'],source_sha=hashlib.sha256(p.read_bytes()).hexdigest())
def main(label):
    assert label.isalnum()and label.startswith('native')
    runs={}
    for f in sorted((Z/'native').glob('z7*.json')):
        if f.name.endswith(('_a.json','_b.json'))and (D/f.stem/'report.json').exists():runs[f.stem]=analyze(f.stem)
    pairs={}
    for name in ('z7nsview','z7nsplain'):
        for key in ('a','b'):
            trial=name+'_'+key;base='z7nsoff_'+key
            if trial not in runs or base not in runs:continue
            _,raw=collect(base);_,new=collect(trial)
            counts=collections.defaultdict(collections.Counter)
            for a,b in zip(raw,new):
                assert a['id']==b['id']
                q=counts[a['kind']]
                if hit(a)==hit(b):continue
                change='gained'if hit(b)else 'lost'
                q[change]+=1
                events=b['diagnostics']['z7']['events']
                obs=next((e['fields']for e in events if e['event']=='native_segment'),{})
                if obs.get('state')=='closed':q[change+'_on_closed']+=1
                if obs.get('after_view'):q[change+'_on_view']+=1
                if not obs:q[change+'_without_native_call']+=1
            pairs[trial]=counts
    out=dict(scope='Dev only. Closure is checked in raw student return IDs. Free actions are verified in the first reply. A grade change on a question with a native call is association only, not proof that the native step caused it.',runs=runs,vs_same_weight_native_off=pairs)
    path=Z/(label+'.json')
    with path.open('x')as f:json.dump(out,f,indent=2)
    print(len(runs),hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':main(sys.argv[1])
