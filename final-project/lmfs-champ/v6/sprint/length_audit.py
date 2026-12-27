"""Only saved public Dev responses, only aggregate lengths. No network or model calls."""
import json,statistics,math,sys,collections,os
from pathlib import Path
from collect import collect
D=Path(__file__).resolve().parent
assert D.name=='sprint7'
os.chdir(D)
def summarize(reqs):
    sizes=[len(r['token_ids']) for r in reqs]
    assert sizes and all(len(r['token_ids'])<=r['max_tokens'] for r in reqs)
    return dict(n=len(reqs),p50=statistics.median(sizes),p95=sorted(sizes)[math.ceil(.95*len(sizes))-1],
                max=max(sizes),tokens=sum(sizes),finish=collections.Counter(r.get('finish_reason') for r in reqs),
                caps=collections.Counter(r['max_tokens'] for r in reqs),explicit_delimiters=sum(
                    '<think>' in r['text'] or '</think>' in r['text'] for r in reqs))
def run(tag):
    report,rows=collect(tag)
    assert not any(report['summary'][k] for k in ('calib_requests','locked_holdout_requests'))
    groups=collections.defaultdict(list)
    truncated=collections.Counter()
    kinds=collections.Counter()
    scoring=collections.Counter()
    for t in rows:
        k=t['kind'];kinds[k]+=1
        hits=0
        for r in t['requests']:
            if 'token_ids' not in r:scoring[k]+=1;continue
            a=(k,r['stage'])
            groups[a].append(r)
            hits+=r.get('finish_reason')=='length'
        truncated[k]+=int(hits>0)
    assert len(kinds)==7 and all(t==56 for t in kinds.values())
    tail=collections.Counter()
    if tag in ('mb_tail','mb_overlay'):
        for r in rows:
            if r['kind']!='math':continue
            x=r['diagnostics'].get('verify',{}).get('meta',{}).get('math_tail')
            if not x:
                tail['missing']+=1
                continue
            tail['questions']+=1
            tail['reason_'+x['reason']]+=1
            tail['retained']+=x['retained']
            for slot in x['slots']:tail['slot_'+slot['status']]+=1
    return dict(truncated_questions=truncated,scoring_instrumented=scoring,rows=len(rows),tail=tail,
        stages={k+'_'+p:summarize(x) for (k,p),x in sorted(groups.items())})
out=D/sys.argv[1]
assert out.parent==D and out.suffix=='.json' and not out.exists()
res={tag:run(tag) for tag in ['ma_full','mb_full','ma_repeat','mb_repeat','mb_control_2','mb_shared_4','mb_shared_2','mc_full','md_full','mb_tail','mb_overlay']
     if (D/tag/'report.json').exists() and (D/tag/'exit').exists()}
with out.open('x') as f:json.dump(res,f,indent=2)
print([(k,sum(v['truncated_questions'].values())) for k,v in res.items()])
