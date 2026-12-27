"""Rank repeated full evaluations without ever joining answer strings into an inference path."""
from pathlib import Path
import collections,statistics,math,hashlib,json,sys,os,random
import rank
from rank import D,Z,KINDS,diff,meanbanks,ident
def rp(runs,names):
    return [runs[n]for n in names]
def lineage(pair):
    return 'z7'+pair[len('z7swap'):] if pair.startswith('z7swap')else pair
def family(r,tags):
    assert len(tags)in(2,4)and {r[n]['seed']for n in tags}=={6101,6102}
    trial=rp(r,tags)
    assert len({(x['policy'],x['weight'])for x in trial})==1
    observed=set().union(*(set(x['missed_stable'])for x in trial))
    reference=rp(r,rank.REF)
    if len(trial)==4:
        assert {tuple([x['slot'],x['seed']]) for x in trial}=={(g,t)for g in (4,5)for t in (6101,6102)}
    weights=r[tags[0]]['model']
    scores=[x['score'] for x in trial]
    wins=[s>reference[x['seed']-6101]['score']for x,s in zip(trial,scores)]
    operational=all(x['safe']and x['inflight']==2 and x['active']==4 and x['peak']*1048576<20000000000 for x in trial)
    new=all(wins)and not observed and operational
    output=dict(tags=tags,n=len(tags),model=weights,weight=trial[0]['weight'],version=trial[0]['version'],policy=trial[0]['policy'],
       scores=scores,avg=statistics.mean(scores),low=min(scores),high=max(scores),paired=diff(meanbanks(reference),meanbanks(trial)),
       stable_retained=244-len(observed),lost=sorted(observed),beats_all=all(wins),quality=operational,pass_observed=new,qualified_cross=new and len(trial)==4,
       mean_calls=statistics.mean(sum(v['calls'] for v in x['subjects'].values())for x in trial),
       mean_tokens=statistics.mean(sum(v['tokens'] for v in x['subjects'].values())for x in trial),peak=max(x['peak'] for x in trial),p95_worst=max(x['ms95']for x in trial),
       by_subject={k:{n:statistics.mean(t['subjects'][k][n]for t in trial)for n in ('fast','correct','changed','gain','regression','tokens','truncated','calls','p95_ms')}for k in KINDS})
    return output
def summary(s):
    runs=s['runs'];p=s['paired']
    pairs={}
    for k in p:
        if k=='base'or k.startswith('z7swap'):continue
        tags=[k+'_a',k+'_b']
        swap='z7swap'+k[2:]
        if swap in p:tags.extend([swap+'_a',swap+'_b'])
        pairs[k]=family(runs,tags)
    # A fresh control on the opposite card shares two original slot-4 trials;
    # compare it separately, never present this as a fully crossed 2x2 baseline.
    base=family(runs,rank.REF)
    base['name']='original'
    fresh=family(runs,['z7swapbase_a','z7swapbase_b'])if 'z7swapbase'in p else None
    ranked=sorted(pairs,key=lambda k:(-pairs[k]['avg'],-pairs[k]['low'],pairs[k]['mean_calls'],k))
    valid=[k for k in ranked if pairs[k]['qualified_cross']]
    pending=[k for k in ranked if pairs[k]['pass_observed']and pairs[k]['n']==2]
    return dict(scope='Frozen local Dev 28. Each student run grades 392 first independent solutions. Same 28 banks across all trials, not an independent test. Bootstrap intervals are descriptive, no correction for selection.',
        runs=len(runs),baseline=base,fresh_control=fresh,families=pairs,qualified=valid,pending=pending,
        unrestricted_best=ranked[:5],snapshot=hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest())
def show(result):
    print('valid runs',result['runs'],'merged policies',len(result['families']))
    for title in ('qualified','pending','unrestricted_best'):
        print(title,[(k,round(t['avg'],3),t['stable_retained'],t['n'])for k in result[title][:8] for t in [result['families'][k]]])
if __name__=='__main__':
    s=rank.gather();r=summary(s);show(r)
    if len(sys.argv)>1:
        label=sys.argv[1];assert label.isalnum()and label.startswith('round')
        for suffix,obj in [('.json',r),('_runs.json',s)]:
            f=Z/(label+suffix)
            with f.open('x')as stream:json.dump(obj,stream,sort_keys=True,separators=(',',':'))
            print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())
