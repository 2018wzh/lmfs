"""Dev aggregates only. Compare runs with the same seeded harness harness and model."""
from pathlib import Path
import json,hashlib,statistics,random,sys
from collections import Counter
from math import ceil
def collect(tag):
    d=Path(tag)
    if not (d/'exit').is_file() or not (d/'exit').read_text().startswith('done 0 ') or not (d/'report.json').is_file():return None
    r=json.loads((d/'report.json').read_text())
    assert r['summary']['total']==448 and not r['summary']['calib_requests'] and not r['summary']['locked_holdout_requests']
    assert r['summary']['snapshot']=='local_bank_sha256' and r['summary']['independent_total']==392
    z=sorted([x for x in map(json.loads,(d/'dev28/dev_v41_details.jsonl').open()) if x['kind']!='object'],key=lambda x:x['id'])
    assert len(z)==len({x['id'] for x in z})==392
    assert hashlib.sha256('\n'.join(t['id']+t['kind'] for t in z).encode()).hexdigest()=='ceaa4cc85bc2d60a3ec656d849a4abb4ba5e0d01bb53d8504c2e6615e95b6926'
    r['primary_p95']=sorted(t['final_ms'] for t in z)[ceil(.95*len(z))-1]
    r['by_bank']={b:sum((15 if x['kind'] in ('cast','code') else 10) for x in z if x['id'].rsplit('-',1)[0]==b and x['final_grade']=='correct') for b in sorted(set(x['id'].rsplit('-',1)[0] for x in z))}
    assert len(r['by_bank'])==28 and abs(statistics.mean(r['by_bank'].values())-r['summary']['final_points'])<.00001
    return r,z
def compare(a,b):
    rr,x=a;ss,y=b
    assert [r['id'] for r in x]==[r['id'] for r in y]
    c=Counter()
    for u,v in zip(x,y):
        k=u['kind']
        g=1*(v['final_grade']=='correct')-1*(u['final_grade']=='correct')
        if g:c[(k,'gain' if g>0 else 'loss')]+=1
    diff=[v-rr['by_bank'][k] for k,v in ss['by_bank'].items()]
    rng=random.Random(121714)
    many=sorted(sum(rng.choices(diff,k=28))/28 for _ in range(6000))
    return dict(net=statistics.mean(diff),paired95=[many[149],many[5849]],same_seed=rr['recipe']['seed']==ss['recipe']['seed'],
        same_weight=rr['metadata']['model_checkpoint_hash']==ss['metadata']['model_checkpoint_hash'],
        by_kind={k:dict(gained=c[k,'gain'],lost=c[k,'loss']) for k in sorted(rr['by_kind'])})
if __name__=='__main__':
    results={}
    for path in sorted(Path().glob('*/report.json')):
        x=collect(path.parent.name)
        if x:results[path.parent.name]=x
    comparisons={}
    for k,v in results.items():
        for ref,pair in results.items():
            if pair[0]['recipe']['seed']!=v[0]['recipe']['seed'] or ref==k:continue
            if ref in ('ref_a','ref_b','fix_a','fix_b','fix_b2','ga_full','gb_full','all_a','all_b'):
                comparisons[k+'_vs_'+ref]=compare(pair,v)
    d=dict(runs={n:r for n,(r,x) in results.items()},comparisons=comparisons)
    p=Path(sys.argv[1])
    assert p.parent==Path('.') and p.suffix=='.json'
    p.write_text(json.dumps(d,indent=2)+'\n')
    print(p.name,len(d['runs']),len(d['comparisons']))
