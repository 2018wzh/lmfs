"""Run from L40 V8 root. Read only completed Dev artifacts."""
import hashlib
import json
from collections import Counter
from pathlib import Path

def summarize(path):
    root=path/'dev28'
    m=json.loads(next(root.glob('*summary.json')).read_text())
    rows=list(map(json.loads,next(root.glob('*details.jsonl')).open()))
    assert m['total']==len(rows)==len({r['id'] for r in rows})==448
    assert not m['calib_requests'] and not m['locked_holdout_requests']
    assert set(Counter(r['kind'] for r in rows).values())=={56}
    stable=set(json.loads(Path('evals/l40_gate1/stable.json').read_text()))
    assert len(stable)==244
    def token(r):
        return hashlib.sha256(r['id'].encode()).hexdigest()[:12]
    assert stable <= {token(r) for r in rows}
    good=[r for r in rows if r['final_grade']=='correct']
    counts=Counter(r['kind'] for r in good)
    peak=max(map(int,(path/'mem').open()))
    return dict(run=path.name,counts=counts,points=m['final_points'],retained=len(stable&{token(r) for r in good}),
                p95=m['final_p95_ms'],peak_mib=peak,under_limit=peak*1048576<20_000_000_000,
                errors=m['error_tag_counts'])

if __name__=='__main__':
    print(json.dumps(summarize(Path('evals/l40_gate1/mb'))))
    for flag in sorted(Path('evals/w12').glob('*/done')):
        print(json.dumps(summarize(flag.parent)))
