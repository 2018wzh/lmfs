import json,re,random,time
from pathlib import Path
from harness.arc_dsl_v8 import solve_arc_cpu
from harness.arc_consistency import solve_arc_cpu as fallback

def grid(s):
    return [list(map(int,line)) for line in s.strip().splitlines()]

def collect():
    rows=[]
    for path in sorted(Path('data_prep/releases/v8ready/train/reference').glob('*.jsonl')):
        for line in path.open(encoding='utf8'):
            r=json.loads(line)
            if r['input']['kind']=='arc': rows.append(r)
    random.Random(6101).shuffle(rows)
    with open('status/w12_arc.jsonl','w') as out:
        for r in rows:
            p=r['input']['prompt']
            g=[grid(x) for x in re.findall(r'(?:^|\n)([0-9]+(?:\n[0-9]+)*)',p)]
            assert len(g)%2 and len(g)>=3
            pairs=list(zip(g[:-1:2],g[1::2]))
            t=time.perf_counter()
            a=solve_arc_cpu(pairs,g[-1],budget_ms=100)
            left=180-int((time.perf_counter()-t)*1000)
            if not a and left>0: a=fallback(pairs,g[-1],budget_ms=left)
            ms=(time.perf_counter()-t)*1000
            print(json.dumps([r['group_id'],r['id'],len(p),ms,a['rule'] if a else '',int(bool(a) and a['output']==grid(r['final']))]),file=out,flush=True)
if __name__=='__main__': collect()
