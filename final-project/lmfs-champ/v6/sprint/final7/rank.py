"""Post-hoc Dev-only, paired by bank. Never imported by the solver. No answers in the output."""
from pathlib import Path
from collections import Counter,defaultdict
import os,sys,json,statistics,random,math,hashlib,re
Z=Path(__file__).resolve().parent
D=Z.parent
os.chdir(D);sys.path.insert(0,str(D))
from collect import collect
KINDS=['poem','math','arc','cast','code','picture','riddle']
BAD=('BACKEND_ERROR','TIMEOUT','EMPTY_OUTPUT','ILLEGAL_ACTION')
REF=['mb_tuning2','mb_tuning']
def ident(uid):return hashlib.sha256(('v7-final-result/'+uid).encode()).hexdigest()[:12]
def quant(x,q):return round(sorted(x)[math.ceil(len(x)*q)-1],3)if x else None
def hit(v):return v['final_grade']=='correct'
def stats(rows):
    return {k:dict(n=len(items),correct=sum(map(hit,items)),fast=sum(x['fast_grade']=='correct'for x in items),
         changed=sum(x['fast']!=x['final']for x in items),gain=sum(x['fast_grade']!='correct'and hit(x)for x in items),
         regression=sum(x['fast_grade']=='correct'and not hit(x)for x in items),empty=sum(not x['final']for x in items),
         tokens=sum(len(r.get('token_ids',[])) for x in items for r in x['requests']),
         truncated=sum(r.get('finish_reason')=='length'for x in items for r in x['requests']),
         calls=sum(len(x['requests'])for x in items),p95_ms=quant([x['final_ms']for x in items],.95))
         for k in KINDS for items in [[v for v in rows if v['kind']==k]]}
def diff(a,b):
    assert a.keys()==b.keys()
    d=[b[k]-a[k]for k in sorted(a)]
    assert len(d)==28
    rng=random.Random(170612)
    samples=sorted(sum(rng.choices(d,k=28))/28 for _ in range(8000))
    return dict(delta=round(statistics.mean(d),5),lo=round(samples[199],5),hi=round(samples[7799],5),
                improved=sum(x>0 for x in d),worse=sum(x<0 for x in d),unchanged=d.count(0))
def card(r,rows,known,ref):
    q=r['summary'];s=r['recipe'];meta=r['metadata']
    assert q['snapshot']=='local_bank_sha256'and q['total']==448 and q['independent_total']==392 and not q['calib_requests']and not q['locked_holdout_requests']
    assert {x['kind'] for x in rows}==set(KINDS)
    assert meta['vllm_version']=='0.35.0'and meta['dtype']=='bfloat16'
    by=stats(rows)
    clean=not any(q['error_tag_counts'].get(k)for k in BAD) and not q['http_400_count']and not sum(m['empty']for m in by.values())
    covered=[x['diagnostics'].get('z7')for x in rows if 'z7' in x['diagnostics']]
    assert all(len([e for e in t['events'] if e['event']=='final_decision'])==1 for t in covered)
    drops=sum(t['dropped']for t in covered)
    guards=[x for x in rows if x['id']in known and not hit(x)]
    pair=defaultdict(Counter)
    for x,y in zip(ref,rows):
        assert x['id']==y['id']and x['kind']==y['kind']
        if hit(x)!=hit(y):pair[x['kind']]['won'if hit(y)else 'lost']+=1
    normalized={k:s['runtime'][k]for k in sorted(s['runtime'])if k!='serving/launch_vllm.py'}
    pol=hashlib.sha256(json.dumps(dict(runtime=normalized,settings=s['settings']),sort_keys=True).encode()).hexdigest()
    return dict(seed=s['seed'],slot=s['slot'],version=s['version'],model=s['model'],weight=meta['model_checkpoint_hash'],
        safe=clean and not drops,full_coverage=len(covered),dropped=drops,score=q['final_points'],fast=q['fast_points'],
        error=q['error_tag_counts'],http400=q['http_400_count'],peak=meta['peak_observed_gpu_mib'],policy=pol,
        ms95=round(r['primary_p95'],2),subjects=by,missed_stable={ident(x['id']):x['kind'] for x in guards},
        matched=pair,banks={ident(b):v for b,v in r['by_bank'].items()},active=s['active_limit'],inflight=s['questions_in_flight'])
def meanbanks(pair):
    return {k:statistics.mean(p['banks'][k]for p in pair)for k in pair[0]['banks']}
def gather():
    ready={}
    for n in REF+['vh71_a','vh71_b']+sorted(p.name for p in D.glob('z7*_*')if p.is_dir()and re.fullmatch('z7[a-z_0-9]+_[ab]',p.name)):
        z=collect(n)
        if z:ready[n]=z
    prev=[ready[t][1]for t in REF];known=set.intersection(*[{x['id']for x in rows if hit(x)}for rows in prev])
    assert len(known)==244
    result={};groups=defaultdict(list)
    for n,(r,rows) in ready.items():
        i=r['recipe']['seed']-6101
        assert i in (0,1)
        a=result[n]=card(r,rows,known,prev[i])
        key='base' if n in REF else n[:-2]
        groups[key].append(a)
    checks={};both={}
    for k,items in groups.items():
        if len(items)<2:continue
        assert len(items)==2
        a,b=sorted(items,key=lambda x:x['seed'])
        assert (a['seed'],b['seed'])==(6101,6102)
        assert a['weight']==b['weight'] and a['policy']==b['policy'] and a['active']==b['active']==4 and a['inflight']==b['inflight']==2
        lost=set(a['missed_stable'])|set(b['missed_stable'])
        wins=a['score']>result[REF[0]]['score']and b['score']>result[REF[1]]['score']
        checks[k]=dict(mean=round((a['score']+b['score'])/2,6),scores=[round(a['score'],4),round(b['score'],4)],
            lost=len(lost),retained=len(known)-len(lost),vs_mb=diff(meanbanks(groups['base']),meanbanks(items)),
            beats_both=wins,candidate_gate=bool(wins and not lost and a['safe']and b['safe']),
            subject_avg={s:(a['subjects'][s]['correct']+b['subjects'][s]['correct'])/2 for s in KINDS})
        both[k]=meanbanks(items)
    experiments={}
    for left,right in [('z7mb','z7ce'),('z7ce','z7lang'),('z7ce','z7vis'),('z7ce','vh71'),('z7lang','vh71'),('z7vis','vh71'),
                       ('z7ff','z7df'),('z7fz','z7dz'),('z7ff','z7fz'),('z7df','z7dz'),('z7arcguard','z7safe')]:
        if left in both and right in both:experiments[left+'_to_'+right]=diff(both[left],both[right])
    return dict(scope='Frozen local Dev 28 only. Bootstrap resamples banks after averaging both seeds. Selection statistics, not a blind claim. Gate is provisional until rehearsals.',
        stable=len(known),runs=result,paired=checks,comparisons=experiments)
if __name__=='__main__':
    r=gather()
    if len(sys.argv)>1:
        assert re.fullmatch('rank[a-z0-9_]+',sys.argv[1])
        with (Z/(sys.argv[1]+'.json')).open('x')as f:json.dump(r,f,indent=2)
    print(json.dumps({k:[round(v['score'],3),len(v['missed_stable']),v['safe']]for k,v in r['runs'].items()}))
    print('provisional',[k for k,a in r['paired'].items()if a['candidate_gate']])
