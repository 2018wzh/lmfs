import json, re, statistics, csv, collections
from pathlib import Path
from cases import cases
cards={t['id']:c for t,c in cases() if t['kind']=='arc'}
decoder=json.JSONDecoder()
def valid_grid(x):
    return isinstance(x,list) and bool(x) and isinstance(x[0],list) and bool(x[0]) and all(isinstance(r,list) and len(r)==len(x[0]) and all(type(v)==int and 0<=v<=9 for v in r) for r in x)
results=[]
for model in ('ecnu-plus','ecnu-max','Qwen3.5-4B-Base','gemma-3-4b-pt','ecnu-plus-arc-constrained','ecnu-max-arc-constrained','Qwen3.5-4B-Base-arc-constrained','gemma-3-4b-pt-arc-constrained'):
    d=[json.loads(l) for l in Path(model+'.jsonl').read_text(encoding='utf8').splitlines()]
    for r in d:
        if r['kind']!='arc':continue
        a=r['answer']
        expected=json.loads(cards[r['id']]['reference'])
        try: strict=valid_grid(json.loads(a)) and json.loads(a)==expected
        except (ValueError,TypeError):strict=False
        found=[]
        for m in re.finditer(r'\[\s*\[',a):
            try: grid,end=decoder.raw_decode(a[m.start():])
            except ValueError: continue
            if valid_grid(grid):found.append(grid)
        last=found[-1] if found else None
        results.append(dict(model=model,id=r['id'],finish=r.get('finish','unknown'),tokens=r['tokens'],seconds=round(r['seconds'],3),strict_correct=strict,extractable=bool(found),last_correct=last==expected,any_correct=any(g==expected for g in found),num_matrices=len(found)))
with open('arc-diagnostic.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)
for model in dict.fromkeys(r['model'] for r in results):
    d=[r for r in results if r['model']==model]
    print(model,len(d),{k:sum(r[k] for r in d) for k in ('strict_correct','extractable','last_correct','any_correct')},'tokens median',statistics.median(r['tokens'] for r in d),'over10s',sum(r['seconds']>10 for r in d),'multiple grids',sum(r['num_matrices']>1 for r in d),'finish',collections.Counter(r['finish'] for r in d))


