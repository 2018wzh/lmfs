import json,math
from collections import Counter
from pathlib import Path
for kind in ("arc","code","cast"):
    results=[]
    for flag in "01":
        d=Path(kind+flag)
        if not (d/"done").exists():
            continue
        rows=[json.loads(line) for line in (d/"dev28/dev_v41_details.jsonl").read_text().splitlines()]
        assert len(rows)==len({r["id"] for r in rows})==56
        assert all(r["kind"]==kind for r in rows)
        results.append({r["id"]:r["final_grade"]=="correct" for r in rows})
        print(d,sum(results[-1].values()),"blank",sum(not r["final"].strip() for r in rows),
              "p95",round(sorted(r["final_ms"] for r in rows)[math.ceil(.95*len(rows))-1],2),
              "peak",max(map(int,(d/"mem").read_text().split())),
              Counter(x for r in rows for x in r["error_tags"]),
              Counter((d/"routes.log").read_text().splitlines()).most_common(5))
    if len(results)==2:
        a,b=results
        assert a.keys()==b.keys()
        print(kind,"gain",sum(b[k] and not a[k] for k in a),"loss",sum(a[k] and not b[k] for k in a))
