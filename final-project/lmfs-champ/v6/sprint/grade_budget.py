"""Blind answer vs budgeted answer vs visible transcription and deterministic, verifiable solution."""
import hashlib,json,math,statistics
from collections import Counter,defaultdict
from decimal import Decimal,InvalidOperation
from pathlib import Path
D=Path(__file__).parent
train=D.parent/'diagrams/records.jsonl'
assert hashlib.sha256(train.read_bytes()).hexdigest()=='ce9125cebfaa3f96ece4c47c5bf344eab4e75391cea9cd67126918293587c660'
rows={r['id']:r for r in map(json.loads,train.read_text('utf8').splitlines())}
def solve(p,s):
    # No answer key, task IDs, image metadata or stored outputs are accessed here.
    g=json.loads(s.strip().removeprefix('```json').removesuffix('```').strip())
    if 'adjacent angles' in p:
        assert len(g)==2 and all(type(x)==int and 0<x<180 for x in g) and sum(g)<180
        return Decimal(180-sum(g))
    assert isinstance(g,list) and 1<=len(g)<=12 and 1<=len(g[0])<=15
    assert all(isinstance(row,list) and len(row)==len(g[0]) and all(type(x)==int and 0<=x<=99 for x in row) for row in g)
    if 'stack of unit cubes' in p:return Decimal(sum(map(sum,g)))
    if 'percentage' in p:
        assert all(v in (0,1) for row in g for v in row)
        return 100*Decimal(sum(map(sum,g)))/(len(g)*len(g[0]))
    assert 'right or down' in p and ('largest' in p or 'smallest' in p)
    opt=max if 'largest' in p else min
    prev=[]
    for i,line in enumerate(g):
        row=[]
        for j,v in enumerate(line):
            adjacent=([prev[j]] if i else [])+([row[j-1]] if j else [])
            row.append(v+opt(adjacent or [0]))
        prev=row
    return Decimal(prev[-1])
def score():
    ids=json.loads((D/'budget_inputs.json').read_text())
    data=[json.loads(line) for line in (D/'budget_outputs.jsonl').read_text('utf8').splitlines()]
    assert len(data)==len(set((r['id'],r['budget']) for r in data))==4*len(ids)
    labels={}
    for item in data:
        gt=rows[item['id']]
        assert item['id'] in ids and gt['meta']['split']=='train' and gt['meta']['image_sha256']==item['image_sha256']
        try:
            txt=item['answer'].strip()
            value=solve(gt['prompt'],txt) if item['arm']=='facts' else Decimal(txt)
            good=value.is_finite() and value==Decimal(str(gt['meta']['answer']))
        except (ValueError,AssertionError,IndexError,KeyError,TypeError,InvalidOperation,ArithmeticError):
            good=False
        labels[(item['id'],item['budget'])]=bool(good)
    report={'n':len(ids),'scope':'24 training-side generated pairs, 12 images per family; fixed template, not student performance','arms':{}}
    for mode in [0,96,320,-1]:
        batch=[r for r in data if r['budget']==mode]
        assert len(batch)==48
        num=Counter()
        grouped=defaultdict(list)
        change=Counter()
        for it in batch:
            i=it['id'];m=rows[i]['meta']
            success=labels[(i,mode)]
            num[m['family']]+=int(success)
            grouped[m['group_id']].append(success)
            direct=labels[i,0]
            change['gained']+=int(success and not direct)
            change['lost']+=int(direct and not success)
        assert len(grouped)==24 and all(len(a)==2 for a in grouped.values())
        report['arms'][str(mode)]=dict(correct=sum(num.values()),by_type=num,both_in_pair=sum(all(a) for a in grouped.values()),
            change=change,finish=Counter(t.get('finish','error') for t in batch),
            avg_output=round(statistics.mean(r.get('tokens',0) for r in batch),2),
            avg_reasoning=round(statistics.mean(r.get('reasoning',0) for r in batch),2),
            wall_ms_median=round(statistics.median(r['wall_ms'] for r in batch),2))
    (D/'budget_summary.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
    print(report)
if __name__=='__main__':score()
