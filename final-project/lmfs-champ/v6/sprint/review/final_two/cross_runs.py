"""Historical overlap only. There is no role in this file for online inference or model selection by ID."""
from pathlib import Path
from collections import Counter
import statistics,hashlib,json,random
D=Path(__file__).resolve().parent
def load(p):return json.loads((D/p).read_bytes())
dev=load('../dev.json');tags=dev['runs']
q=dev['questions']
cats='poem math arc cast code picture riddle'.split()
ids=sorted(i for i,t in q.items() if t['kind'] in cats)
assert len(ids)==392 and hashlib.sha256('\n'.join(i+q[i]['kind']for i in ids).encode()).hexdigest()=='ceaa4cc85bc2d60a3ec656d849a4abb4ba5e0d01bb53d8504c2e6615e95b6926'
kinds={k:set(i for i in ids if q[i]['kind']==k)for k in cats}
points={k:15 if k in ('cast','code') else 10 for k in cats}
def score(s):return sum(points[k]*len(kinds[k]&s)for k in cats)/28
def packet(s):
    return dict(n=len(s),by_kind={k:len(v&s)for k,v in kinds.items()},points=score(s))
rows={};rep={}
for p,prefix in [('gen2_matrix_6',''),('l40_matrix_5','L-')]:
    controls=load('../../'+p+'.json')['runs']
    bits=load(p+'_bits.json')
    assert bits.keys()==controls.keys()
    for k,r in controls.items():
        s=r['summary'];z=bits[k];key=prefix+k
        assert s['total']==448 and s['snapshot']=='local_bank_sha256' and not s['calib_requests'] and not s['locked_holdout_requests']
        assert s['independent_total']==392 and all(len(f)==392 and set(f)<=set('01') for f in z.values())
        v={i for i,b in zip(ids,z['final']) if b=='1'}
        assert abs(score(v)-s['final_points'])<1e-7
        assert all(len(a&v)==r['by_kind'][c]['final_correct'] for c,a in kinds.items())
        assert all(sum(points[q[i]['kind']] for i in v if i[:-3]==b)==total for b,total in r['by_bank'].items())
        rows[key]=v;rep[key]=r['recipe']
assert len(rows)==35
for t in tags:
    assert rows[t]=={i for i in ids if q[i]['runs'][t]['final']=='correct'}
release=set.union(*(rows[n] for n in tags))
common=set.intersection(*(rows[n] for n in tags))
never=set(ids)-release
def coverage(labels):
    allhit=set.intersection(*(rows[n] for n in labels))
    anyhit=set.union(*(rows[n] for n in labels))
    return dict(n=len(labels),unique_always=packet(allhit&never),unique_ever=packet(anyhit&never),
                lost_always=packet(common-anyhit),union_with_four=packet(release|anyhit))
def pair(a,b):
    x=rows[a];y=rows[b]
    assert rep[a]['seed']==rep[b]['seed']
    return dict(names=[a,b],seed=rep[a]['seed'],arms_match=rep[a]['arms']==rep[b]['arms'],
        versions=[rep[a]['version'],rep[b]['version']],questions=[rep[a].get('questions_in_flight',4),rep[b].get('questions_in_flight',4)],
        gain=packet(y-x),loss=packet(x-y),score_delta=score(y)-score(x),union=packet(y|x))
groups={
 'p305t_4q':['L-fast_arc','L-fast_arc_rep'],
 'p305t_shared':['L-shared_p305','L-shared_p305_2'],
 'p305t_all':[n for n in rows if n.startswith('L-')],
 'gen2':['fix_a','fix_b'],'gb':['batch_b','gb_repeat'],
 'mb_all':[n for n in rows if rep[n]['model']=='mb'],'all35':list(rows)}
pairs=[('mb_full','L-fast_arc'),('mb_repeat','L-fast_arc_rep'),('mb_shared_4','L-shared_p305'),('mb_shared_2','L-shared_p305_2')]
checks=[pair(a,b) for a,b in pairs]
by_subject={k:max(len(z&rows[n]) for n in rows)for k,z in kinds.items()}
bound=sum(by_subject[k]*points[k] for k in cats)/28
static=[]
# A retrospective illustration of using a single donor for picture only or picture plus poem. Not a merged model.
for keys in [('picture',),('picture','poem')]:
    targets=set.union(*(kinds[x]for x in keys))
    diffs=[];blocks=[]
    for a,b in pairs:
        trial=(rows[a]-targets)|(rows[b]&targets)
        diffs.append(dict(recipient=a,donor=b,start=score(rows[a]),composite=score(trial),gain=packet(trial-rows[a]),loss=packet(rows[a]-trial)))
    for bank in sorted({i[:-3] for i in ids}):
        z={i for i in targets if i[:-3]==bank}
        blocks.append(statistics.mean(28*(score(rows[b]&z)-score(rows[a]&z))for a,b in pairs))
    rng=random.Random(1224)
    dist=sorted(statistics.mean(rng.choices(blocks,k=len(blocks)))for t in range(10000))
    static.append(dict(targets=keys,pairs=diffs,paired_mean=statistics.mean(blocks),cluster95=[dist[249],dist[9749]],banks_positive=sum(x>0 for x in blocks),banks_negative=sum(x<0 for x in blocks)))
out=dict(runs=len(rows),official_score_claim=False,scope='Exploratory, reused Dev 28, different hardware. Post-hoc unions and composites are not a deployment.',
    release4=packet(release),common4=packet(common),never4=packet(never),coverage={k:coverage(v)for k,v in groups.items()},
    unhit_all35=packet(set(ids)-set.union(*rows.values())),hypothetical_subject_max=dict(hits=by_subject,points=bound),
    p305t_minus_mb=checks,illustrations=static)
if __name__=='__main__':
    print('verified',len(rows),'runs',len(ids),'items',bound)
    for r in checks:print(r['names'],r['versions'],r['gain']['n'],r['loss']['n'],round(r['score_delta'],3),r['gain']['by_kind'],r['loss']['by_kind'])
    for s in static:print(s['targets'],s['paired_mean'],s['cluster95'],s['banks_positive'],s['banks_negative'])
    (D/'cross_runs.json').write_bytes(json.dumps(out,indent=2,sort_keys=True).encode('utf8'))
