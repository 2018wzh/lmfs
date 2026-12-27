"""Post-hoc, score-only replay. No inference or feedback to any answering process."""
import json, math, re, sys
from pathlib import Path
ROOT = Path('/sata/public/zhw/lmfs-v6')
BUDGETS = (1000, 1500, 2000, 2500, 3000, 3500, 4000, 4300, 4700, 5000, 6000, 8000, 15000)
def curve(rows):
    def pct(xs, q):
        return round(sorted(xs)[math.ceil(q * len(xs)) - 1], 1)
    def pts(row):
        return 15 if row['kind'] in ('cast','code') else 10
    def ok(row, key):
        return int(row[key + '_grade']=='correct')
    result = dict(n=len(rows), fast_p95=pct([r['fast_ms'] for r in rows],.95),
                  final_p95=pct([r['final_ms'] for r in rows],.95),
                  full_raw=sum(pts(r)*ok(r,'final') for r in rows), points={})
    for t in BUDGETS:
        cnt=empty=raw=late=gain=loss=0
        for r in rows:
            use='final' if r['final_ms']<=t else 'fast' if r['fast_ms']<=t else None
            pending = r['final_ms']>t
            got=ok(r,use) if use else 0
            assert got==0 or r[use]
            cnt+=got
            empty+=int(not use or not r[use])
            raw+=got*pts(r)
            late+=int(pending)
            gain+=int(got<ok(r,'final'))
            loss+=int(got>ok(r,'final'))
        result['points'][t]=dict(correct=cnt,empty=empty,raw=raw,late=late,gained_later=gain,lost_later=loss)
    return result

def read_run(tag):
    assert re.fullmatch('[a-z0-9_]+',tag)
    d=ROOT/tag
    assert (d/'exit').read_text().startswith('done 0 ')
    p=d/'dev28'
    run=json.loads((p/'dev_v41_run.json').read_text())
    assert run['split']=='dev' and run['concurrency']==4 and not run['calib_requests'] and not run['locked_holdout_requests']
    s=json.loads((p/'dev_v41_summary.json').read_text())
    assert s['snapshot']=='local_bank_sha256' and s['total']==448
    rows=[r for r in map(json.loads,(p/'dev_v41_details.jsonl').open()) if r['kind']!='object']
    assert len(rows)==len({r['id'] for r in rows})==392
    assert all(0<=r['fast_ms']<=r['final_ms']+.1 and r['final_grade'] in ('correct','wrong','review') for r in rows)
    groups={k:curve([r for r in rows if r['kind']==k]) for k in sorted(set(r['kind'] for r in rows))}
    assert len(groups)==7 and all(g['n']==56 for g in groups.values())
    overall=curve(rows)
    assert abs(overall['full_raw']/28-s['final_points'])<1e-5
    return dict(total=overall,by_kind=groups,model=run['model_checkpoint_hash'],run=tag)
if __name__=='__main__':
    assert __debug__
    out=ROOT/'summaries'/sys.argv[1]
    assert out.parent==ROOT/'summaries' and re.fullmatch(r'curve_[a-z0-9_]+\.json',out.name)
    runs={tag:read_run(tag) for tag in sys.argv[2:]}
    with out.open('x') as f:
        json.dump(dict(runs=runs,scope='local Dev 28; four questions in flight; use final else first else empty; excludes object, PK, help and judge latency'),f,indent=2)
    for tag,r in runs.items():
        c=r['total']
        print(tag,c['fast_p95'],c['final_p95'], c['points'][4700],[(t,round(g['raw']/28,2)) for t,g in c['points'].items()])
        print('late by kind at 4700', {k:g['points'][4700]['late'] for k,g in r['by_kind'].items() if g['points'][4700]['late']})
