"""Replay a single observed prefix under four branch choices on diagnostic-only training-side art."""
from pathlib import Path
import asyncio,json,hashlib,sys,statistics,os,collections
from decimal import Decimal
from types import SimpleNamespace
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D/'matrix72'),str(D.parent/'transfer_math')]
from harness import math_guard,math_fusion,exact_check,fact_calc,sandbox
from contracts import prompt_protocol as pp
import generate as gen
sha=lambda b:hashlib.sha256(b).hexdigest()
def source():
    f=D.parent/'transfer_math/records.jsonl'
    assert sha(f.read_bytes())=='6580249bab26f8807a07b1035139458f3f787a9d3074266b76915625a20acb36'
    items={r['id']:r for r in map(json.loads,f.read_bytes().splitlines())}
    assert len(items)==96 and all(r['meta']['split']=='train'and r['meta']['diagnostic_only']and not r['meta']['eligible_for_training'] for r in items.values())
    for kind in ('angular','percent','stack','route'):
        for index in range(12):
            prompt,samples,_=gen.pair(kind,index)
            for data in samples:
                blob,label,_=gen.example(kind,index,data)
                t=items[sha(blob)[:24]]
                assert label==t['meta']['answer'] and sha(blob)==t['meta']['image_sha256']
                t.update(text=prompt+' Give only the number.',facts=sorted(data) if kind=='angular' else data)
    assert all('facts'in t for t in items.values())
    return items
def numeric(q,val):
    try:return bool(val)and Decimal(str(val))==Decimal(str(q['meta']['answer']))
    except ArithmeticError:return False
async def score(q,row,pool):
    memo={}
    task=fact_calc.classify(q['text'])
    assert task.kind==row['task']and row['direct']['image_sha']==q['meta']['image_sha256']
    data={}
    def record(name,val,cost,cuts=0,**kwargs):
        data[name]=dict(ok=bool(numeric(q,val)),valid=bool(val),tokens=cost,cut=cuts,**kwargs)
    def program(raw):
        code=pp.strip_markdown_fences(raw or '').strip()
        if code not in memo:
            v=None
            if code and not sandbox.check_ast_compliance(code):
                r=pool.eval_math_calc(code,timeout_s=1.0)
                if r.get('status')=='done':
                    v=r.get('result')
                    exact=exact_check.exact_integer(code,v)
                    if exact is not None:v=exact
            memo[code]=v
        return memo[code]
    fast=math_guard.strict_numeric(row['direct']['text'])
    record('direct',fast,row['direct']['tokens'],int(row['direct']['finish']=='length'))
    signatures=set()
    for j,o in enumerate(row['early']):
        val=math_guard.calc_numeric(program(o['text']))
        record('program'+str(j),val,o['tokens'],int(o['finish']=='length'))
        if fast and val and Decimal(fast)==Decimal(val)and o['finish']!='length':
            signatures.add(math_fusion.canonical_ast_signature(pp.strip_markdown_fences(o['text']).strip()))
    would_exit=len(signatures)==2
    for i,o in enumerate(row['facts']):
        val=None;facts=None
        try:
            facts=fact_calc.parse(task,SimpleNamespace(text=o['text'],finish_reason=o['finish']),bool(i))
            val=fact_calc.compute(task.kind,facts)
        except (TypeError,ValueError,ArithmeticError,IndexError):pass
        record('facts'+str(i),val,o['tokens'],int(o['finish']=='length'),exact=facts==q['facts'])
    for i,o in enumerate(row.get('readers',[])):
        val=None;facts=None
        try:
            facts=fact_calc.parse(task,SimpleNamespace(text=o['text'],finish_reason=o['finish']),False)
            val=fact_calc.compute(task.kind,facts)
        except (TypeError,ValueError,ArithmeticError,IndexError):pass
        record('check'if i==0 else 'bare',val,o['tokens'],int(o['finish']=='length'),exact=facts==q['facts'])
    async def fuse(name,requests):
        async def calc(src,timeout):return dict(value=program(src))
        async def generate(specs):
            for spec in specs[len(requests):]:spec['skipped']=True
            return [o['text']for o in requests]
        res=await math_fusion.run_math_multi_calc(q['text'],None,fast,bool(fast),generate,calc,budget_s=12.)
        res=exact_check.preserve_fast(res,fast)
        val=res.get('chosen') if res.get('valid')and (not fast or res['confidence']>=.70) else fast
        record(name,val,sum(o['tokens']for o in [row['direct'],*requests]),sum(o['finish']=='length'for o in [row['direct'],*requests]),rule=res['source'])
    await fuse('prefix',row['early'])
    for budget,caps in [('fixed',[160,160]),('dynamic',row['dynamic'])]:
        for zoom in ('full','zoom'):
            view=zoom if row['zoom']else 'full'
            tail=[row['branches'][f'2_{caps[0]}_{view}'],row['branches'][f'3_{caps[1]}_full']]
            assert tail[0]['prompt_sha']==row['branches'][f'2_160_full']['prompt_sha']
            assert tail[0]['image_sha']==(row['zoom']['sha256']if view=='zoom'else q['meta']['image_sha256'])
            await fuse(budget+'_'+zoom,[*row['early'],*tail])
    return dict(id=row['id'],group=q['meta']['group_id'],family=q['meta']['family'],would_exit=would_exit,
                zoom_ready=bool(row['zoom']),would_have_time=row['seconds']>=1.1,
                cap_changed=row['dynamic']!=[160,160],dynamic=row['dynamic'],obs=data)
def summary(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[r['group']].append(r)
    report={}
    if not rows:return {'n':0}
    for mode in sorted(set.intersection(*(set(r['obs'])for r in rows))):
        ok=lambda t:t['obs'][mode]['ok']
        z=[r['obs'][mode]for r in rows]
        report[mode]=dict(hit=sum(ok(t) for t in rows),valid=sum(v['valid']for v in z),
           pairs_both=sum(len(g)==2 and all(ok(t)for t in g) for g in groups.values()),
           mean_tokens=round(statistics.mean(t['tokens']for t in z),2),trunc=sum(t['cut']for t in z),
           gain=sum(ok(t) and not t['obs']['prefix']['ok']for t in rows),
           lost=sum(not ok(t) and t['obs']['prefix']['ok']for t in rows))
        if 'exact' in z[0]:report[mode]['exact']=sum(t['exact']for t in z)
    return dict(n=len(rows),modes=report)
async def main(label):
    ref=source();path=D/(label+'.jsonl')
    rows=list(map(json.loads,path.read_bytes().splitlines()))
    assert len(rows)==96 and set(ref)=={r['id']for r in rows}
    os.environ['V6_MATH_SINGLE']='guard'
    scored=[]
    with sandbox.SandboxPool(1)as pool:
        for r in rows:scored.append(await score(ref[r['id']],r,pool))
    runs={'all':summary(scored),'early':summary([r for r in scored if r['would_exit']]),
          'tables':summary([r for r in scored if r['family']!='angular']),
          'deep':summary([r for r in scored if not r['would_exit']]),
          'view_eligible':summary([r for r in scored if r['zoom_ready']and r['would_have_time']and not r['would_exit']]),
          'budget_changed':summary([r for r in scored if r['cap_changed']and not r['would_exit']])}
    for fam in ('angular','percent','stack','route'):runs[fam]=summary([r for r in scored if r['family']==fam])
    out=dict(scope='Preselected 96 synthetic held-aside cases, same early outputs. Isolated replays with no live deadline or fact arbitration. Early group means content eligible, not guaranteed timely. No training.',sha=sha(path.read_bytes()),groups=runs)
    (D/(label+'.summary.json')).write_text(json.dumps(out,indent=2))
    (D/(label+'.graded.jsonl')).write_text(''.join(json.dumps(r)+'\n'for r in scored))
    for k,t in runs.items():
        if k in ('all','early','deep'):print(k,t['n'],{name:v['hit'] for name,v in t.get('modes',{}).items()})
if __name__=='__main__':asyncio.run(main(sys.argv[1]))
