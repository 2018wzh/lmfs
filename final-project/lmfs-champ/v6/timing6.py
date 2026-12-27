"""Post-hoc timing summary. Never reads questions or answers, and never calls a model."""
from pathlib import Path
import json,statistics,math,sys
from collections import Counter
W=Path('/sata/public/zhw/lmfs-v6')
def stats(stage):
    p=W/stage/'dev28'
    run=json.loads((p/'dev_v41_run.json').read_text())
    assert run['split']=='dev' and run['concurrency']==4 and not run['calib_requests'] and not run['locked_holdout_requests']
    ss=json.loads((p/'dev_v41_summary.json').read_text())
    assert ss['snapshot']=='local_bank_sha256' and ss['total']==448
    rows=[r for r in map(json.loads,open(p/'dev_v41_details.jsonl')) if r['kind']!='object']
    assert len(rows)==392
    def group(items):
        fast=[r['fast_ms'] for r in items]
        final=[r['final_ms'] for r in items]
        def pct(a,q):return round(sorted(a)[math.ceil(q*len(a))-1],1)
        return dict(n=len(items),fast_p95=pct(fast,.95),final_p95=pct(final,.95),p99=pct(final,.99),maximum=max(round(t,2) for t in final),
            late_final=sum(t>4700 for t in final),late_first=sum(t>4700 for t in fast),
            usable_first=sum(bool(r['fast']) and r['fast_ms']<=4700 for r in items),
            usable_final=sum(bool(r['final']) and r['final_ms']<=4700 for r in items),
            net_corrections_after_4700=sum(int(r['final_grade']=='correct')-int(r['fast_grade']=='correct') for r in items if r['final_ms']>4700),
            hypothetical_late_final_ms={str(rate):sum(t*rate>4700 for t in final) for rate in (.8,1.,1.2,1.5)})
    return dict(total=group(rows),subjects={k:group([r for r in rows if r['kind']==k]) for k in sorted({r['kind'] for r in rows})},
        harness='frozen local Dev28 4 questions in flight; no PK; timings exclude network to judge',startup=run['startup_s'])
d={name:stats(name) for name in sys.argv[1:]}
for name,g in d.items():print(name,g['total'],g['subjects']['arc'])
(W/'summaries/timing6.json').write_text(json.dumps(d,indent=2)+'\n')
