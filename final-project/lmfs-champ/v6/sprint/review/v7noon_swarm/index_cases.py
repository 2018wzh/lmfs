"""Assemble de-identified paired evidence. No solver and no model. Python 3.11+."""
import csv, gzip, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent
F=D.parents[1]/'final7'
ROOT=D.parents[4]
NAMES={'math':'数学','arc':'ARC','cast':'角色','picture':'看图','riddle':'谜语','code':'代码','poem':'诗经','object':'猜物'}
SUB=list(NAMES)[:-1]
LABEL={'correct':'命中','wrong':'判错','review':'待审'}
FIND={'calc':'程序簇','native':'原生末答','vote':'原坐标网格','leaders':'原三序中的首选','majority':'原序严格多数','short':'普通另答','known_code':'已获分同文程序','verse':'补文','list':'后续猜测'}
PAIRS={'main':['z7ymbpick_a','z7ymbpick_b'],'mb':['mb_tuning2','mb_tuning'],'control':['z7ezoom_a','z7ezoom_b'],'lab':['z7nsview_a','z7nsview_b']}
def read(p):return json.loads((D/p).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pts(k):return 0 if k=='object' else 15 if k in ('code','cast')else 10
def dump(p,v):
    (D/p).write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n','utf8')
def frozen():
    cfg=read(F/'roundnoon_runs.json')['runs']
    families=read(F/'roundnoon.json')['families']
    main=PAIRS['main']
    yes=defaultdict(set);focus={t:{} for t in main}
    kinds={};banks={};counts=Counter();known=set()
    for n in range(1,4):
        meta=read(F/f'atlas{n}.json')
        p=F/meta['file']
        assert sha(p)==meta['sha'] and not known.intersection(meta['runs'])
        known.update(meta['runs'])
        for name,expected in zip(main,['6cb6a512112f79478199dabb51928b72071b8f31f12ac805b5e0f16c4d21ed5d','a1cd95c0e9d31928ef5df8a506a7bd4085089189aed016dcbe3939390a63ac41']):
            if name in meta['runs']:assert expected==meta['runs'][name]['source_sha256']
        seen=defaultdict(set)
        with gzip.open(p,'rb') as source:
            for row in map(json.loads,source):
                t=row['run'];i=row['id'];k=row['kind']
                assert k in SUB and t in meta['runs'] and i not in seen[t]
                seen[t].add(i)
                assert kinds.setdefault(i,k)==k and banks.setdefault(i,row['bank'])==row['bank']
                counts[t]+=1
                if row['final']=='correct':yes[i].add(t)
                if t in main:
                    assert row['observed'] and not row['dropped']
                    focus[t][i]=row
    assert len(kinds)==392 and len(known)==189 and known==set(cfg) and set(counts.values())=={392}
    for t in known:assert abs(sum(pts(k) for i,k in kinds.items() if t in yes[i])/28-cfg[t]['score'])<1e-7
    assert [cfg[t]['seed']for t in main]==[6101,6102]
    base=read('verified.json');res=read('reserve.json')
    assert len(base)==448 and base.keys()==res.keys()
    assert {i for i,m in base.items()if m['k']!='object'}==kinds.keys()
    practice=read('practice.json')
    assert set(practice['sha'])==set(read(F/'practice_native.json')['trace_sha'])
    assert len(practice['practice'])==48
    rows={}
    for i,meta in base.items():
        k=meta['k'];obj=k=='object'
        assert re.fullmatch('[a-f0-9]{12}',i)
        h={} if obj else dict(count=len(yes[i]),stable=sorted(n for n,v in families.items()if set(v['tags'])<=yes[i]),
                     **{group:[t in yes[i] for t in tags] for group,tags in PAIRS.items()})
        case=dict(id=i,k=k,same=meta['same_final'],quickSame=meta['same_fast'],history=h,game=practice['practice'].get(i))
        for s,t in zip('ab',main):
            ex=meta[s]
            assert all(ex[key]==v for key,v in res[i][s].items())
            if obj:
                info=practice['objects'][i]
                assert info['identical'] and info[s]['n_lines']==1 and not info[s]['question']
                row=dict(fast=ex['first'],final=ex['final'],last='object_top1',tokens_total=ex['tokens'],calls_total=1,
                         cut_total=int(ex['finish']=='length'),final_ms=ex['ms'],fast_ms=ex['ms'],events=[],
                         calls=[dict(stage='fast',tokens=ex['tokens'],limit=ex['limit'],finish=ex['finish'],ms=ex['ms'],view='text')])
            else:
                row=focus[t][i]
                assert k==row['kind']
            def event(name):return next((e for e in row['events']if e['event']==name),{})
            seg=event('native_segment')
            decision=event('native_decision')
            assert ('native_match'in ex)==(seg.get('state')=='closed')
            if seg:
                assert row['kind'] in ('picture','riddle','math')
                assert bool(seg.get('forwarded'))==(k!='riddle')
            if 'verified'in ex:assert ex['verified']
            calls=[{z:c[z] for z in ('order','stage','limit','tokens','view','ms','finish','status','slot','disposition','cluster','check','start','finish_ms') if c.get(z)!=None} for c in row['calls']]
            assert not ex['reserve'] or row['final']!='correct'
            assert set(ex['reserve'])<=FIND.keys()
            case[s]=dict(fast=row['fast'],final=row['final'],last=row['last'],proposal=row.get('proposed'),verify=row.get('verify'),
                ms=row['final_ms'],firstMs=row['fast_ms'],tokens=row['tokens_total'],n=row['calls_total'],cuts=row['cut_total'],
                calls=calls,proof=ex,native=seg,gate=decision.get('decision'),reason=event('native_route').get('reason'),mode=row.get('steps',{}).get('mode'))
        v=[case[s]['final']for s in 'ab']
        assert not case['same'] or v[0]==v[1]
        case['state']='ok' if v.count('correct')==2 else 'swing' if 'correct'in v else 'review' if 'review'in v else 'miss'
        if case['state']=='review':assert v==['review','review']
        rows[i]=case
    assert Counter(c['state']for c in rows.values()if c['k']!='object')==dict(ok=251,swing=4,review=50,miss=87)
    dump('observations.json',rows)
    return rows

def analyze(rows):
    scores={}
    for s in 'ab':
        arr=[(q['k'],q[s])for q in rows.values() if q['k']!='object']
        def total(cond):return sum(pts(k)for k,c in arr if cond(k,c))
        a=Counter()
        for k,c in arr:
            ok=c['final']=='correct'
            p=c['proof'];n=c['native'];win=p.get('native_match')
            a.update(calls=c['n'],tokens=c['tokens'],right=int(ok),rescue=int(ok and c['fast']!='correct'),
                     reversed=int(not ok and c['fast']=='correct'),native=int(bool(n)),closed=int(win!=None),reserve=int(bool(p['reserve'])),
                     bonus=int(win==True and not ok),cost=int(win==False and ok),held=int(c['final']=='review'),wrong=int(c['final']=='wrong'))
        a['raw']=total(lambda k,c:c['final']=='correct')
        a['quick']=total(lambda k,c:c['fast']=='correct')
        a['spare_noncast']=total(lambda k,c:k!='cast' and c['proof']['reserve'])
        a['spare_cast']=total(lambda k,c:k=='cast' and c['proof']['reserve'])
        scores[s]=dict(a)
    assert [scores[s]['raw']for s in 'ab']==[2910,2940]
    assert all(not a['reversed']for a in scores.values())
    assert sum(a['raw']+a['spare_noncast']for a in scores.values())==110*56
    details={}
    for k in NAMES:
        cases={i:c for i,c in rows.items() if c['k']==k}
        assert len(cases)==56
        cases2=[(i,s,c[s])for i,c in cases.items()for s in 'ab']
        wrong=[(i,s) for i,s,c in cases2 if c['final']!='correct']
        left=[(i,s) for i,s,c in cases2 if c['proof']['reserve']]
        native=[(i,s)for i,s,c in cases2 if 'native'in c['proof']['reserve']]
        ns=[c for i,s,c in cases2 if 'native_match' in c['proof']]
        info=dict(states=Counter(c['state']for c in cases.values()),attempts=len(wrong),points=pts(k)*len(wrong)/56,
            alternate=len(left),unique=len(set(i for i,s in left)),rawhits=[sum(c[s]['final']=='correct'for c in cases.values())for s in 'ab'],
            known=sum(bool(c['history'].get('count'))for c in cases.values()if c['state'] in ('miss','review')),
            native=dict(used=sum(bool(c['native'])for _,s,c in cases2),closed=len(ns),matched=sum(c['proof']['native_match']for c in ns),
            gained=len(native),cost=sum(not c['proof']['native_match']and c['final']=='correct'for c in ns)),
            calls=sum(c['n'] for _,s,c in cases2),tokens=sum(c['tokens']for _,s,c in cases2))
        details[k]=info
    agg=dict(scores=scores,details=details)
    dump('metrics.json',agg)
    return agg
if __name__=='__main__':
    assert __debug__
    x=frozen();z=analyze(x)
    print(z['scores'])
    for k,v in z['details'].items():print(k,v['attempts'],v['alternate'],v['unique'],v['native'])
