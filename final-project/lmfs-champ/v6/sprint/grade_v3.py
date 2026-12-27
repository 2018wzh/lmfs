"""Blind image interpretation, independently computed labels and teacher trajectories. No official examples."""
import collections,hashlib,statistics,sys,json,math
from pathlib import Path
from decimal import Decimal
from grade_budget import D,rows,solve
sys.path.insert(0,str(D/'runtime'))
from harness.sandbox import SandboxPool,check_ast_compliance
from contracts import prompt_protocol as pp
def load(f):return list(map(json.loads,(D/f).read_text('utf8').splitlines()))
def valid(x):return x is not None and math.isfinite(float(x))
def evaluate(record,sb):
    q=rows[record['id']]
    assert q['meta']['split']=='train' and q['meta']['image_sha256']==record['image_sha256']
    text=(record.get('answer') or '').strip()
    try:
        if record['budget']==-1:value=solve(q['prompt'],text)
        elif record['budget']==-2:
            src=pp.strip_markdown_fences(text)
            if not src or check_ast_compliance(src):return None
            reply=sb.eval_math_calc(src,1.0)
            if reply.get('status')!='done':return None
            value=Decimal(str(reply.get('result')))
        else:value=Decimal(text)
        return str(value) if valid(value) else None
    except (ArithmeticError,ValueError,TypeError,IndexError,KeyError,AssertionError):return None

def group_summary(ids,scored):
    groups=collections.defaultdict(list)
    for i in ids:groups[rows[i]['meta']['group_id']].append(i)
    assert len(groups)*2==len(ids) and all(len(g)==2 for g in groups.values())
    out={}
    for mode in [0,320,-1,-2,'adaptive']:
        ok={};family=collections.Counter()
        cost=[];thinking=[];elapsed=[];finish=collections.Counter()
        for i in ids:
            # Describe the routing rule only in terms of visible task wording.
            r=rows[i]
            chosen=(0 if 'adjacent angles' in r['prompt'] else -1) if mode=='adaptive' else mode
            a=scored[(i,chosen)]
            ok[i]=bool(a['correct']);family[r['meta']['family']]+=int(ok[i])
            cost.append(a['tokens']);thinking.append(a.get('reasoning',0));elapsed.append(a['wall_ms']);finish[a['finish']]+=1
        out[str(mode)]=dict(correct=sum(ok.values()),by_family=family,both_correct=sum(all(ok[i] for i in g) for g in groups.values()),
            n=len(ids),pairs=len(groups),finish=finish,mean_tokens=round(statistics.mean(cost),2),mean_thinking=round(statistics.mean(thinking),2),
            p50_ms=round(statistics.median(elapsed),2),p95_ms=round(sorted(elapsed)[math.ceil(.95*len(ids))-1],2))
    return out
if __name__=='__main__':
    pilot=json.loads((D/'budget_inputs.json').read_text())
    confirm=sorted(set(rows)-set(pilot))
    assert len(pilot)==48 and len(confirm)==260
    batch=[x for x in load('budget_outputs.jsonl') if x['budget'] in (0,320)]+[r for r in load('budget_v2_outputs.jsonl') if r['budget']!=-1]+load('budget_v3_outputs.jsonl')
    assert len(batch)==4*308 and len(set((r['id'],r['budget']) for r in batch))==len(batch)
    assert not any('error'in r for r in batch)
    with SandboxPool(1) as sb:
        results={}
        for r in batch:
            value=evaluate(r,sb)
            matched=value is not None and Decimal(value)==Decimal(str(rows[r['id']]['meta']['answer']))
            results[r['id'],r['budget']]={k:r[k] for k in ('tokens','reasoning','finish','wall_ms')}|dict(correct=matched,parsed=value is not None)
    evidence={key:group_summary(ids,results) for key,ids in [('pilot',pilot),('remaining',confirm),('all',list(rows))]}
    report=dict(scope='Training-side original synthetic diagrams, all 308 images known to the data-development project. Neither held-out model results nor official Dev.',
        mapping={'0':'numeric answer','320':'numeric answer with thinking budget','-1':'type-specific image-only transcription plus independent code','-2':'teacher-written Python at 160 tokens','adaptive':'direct on adjacent-angle questions, transcription plus deterministic solver otherwise'},
        results=evidence)
    (D/'budget_v3_summary.json').write_text(json.dumps(report,indent=2),'utf8')
    print('all',[(k,r['correct'],r['both_correct'],r['mean_tokens'],r['finish']['length']) for k,r in evidence['all'].items()])
    print('remaining',[(k,r['correct']) for k,r in evidence['remaining'].items()])
