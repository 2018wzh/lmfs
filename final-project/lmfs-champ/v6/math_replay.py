"""Counterfactual selection on the identical four saved completions. Dev only, no live inference."""
import json,asyncio,importlib.util,sys
from collections import defaultdict,Counter
from pathlib import Path
from eval import eval_dev as ev
from harness import math_fusion as current
from harness.sandbox import SandboxPool
from contracts import prompt_protocol as pp
W=Path('/sata/public/zhw/lmfs-v6')
v=W.parent/'lmfs-v5'
spec=importlib.util.spec_from_file_location("previous",v/'harness/math_fusion.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
async def replay(tag,testing,sb):
    d=W/tag/'dev28'
    r=json.loads((d/'dev_v41_run.json').read_text())
    s=json.loads((d/'dev_v41_summary.json').read_text())
    assert s['snapshot']=='local_bank_sha256' and r['split']=='dev' and not r['calib_requests'] and not r['locked_holdout_requests']
    rows={r['id']:r for r in map(json.loads,(d/'dev_v41_details.jsonl').open()) if r['kind']=='math'}
    assert set(testing)==set(rows) and len(rows)==56
    responses={}
    for key,row in rows.items():
        prompt=testing[key].prompt
        codes=[x['text'] for x in row['requests'] if x.get('stage')=='calc']
        fast=row['fast']
        if len(codes)!=4:
            responses[key]={'fast':fast,'chosen':row['final'],'incomplete':True}
            continue
        cache={}
        async def produce(specs):
            return list(codes)
        async def calc(code,timeout_s):
            if code not in cache:
                z=sb.eval_math_calc(code,1)
                cache[code]=z.get('result') if z.get('status')=='done' else None
            return dict(value=cache[code])
        answers={}
        for name,implementation in [('previous',old),('current',current)]:
            x=await implementation.run_math_multi_calc(prompt,None,fast,bool(fast),produce,calc,budget_s=5)
            answers[name]=x['chosen']
            if name=='current':
                answers['basis']=x['source']
                answers['opts']=[str(z['value']) for z in x.get('numeric_evidence',[])]
        first=pp.strip_markdown_fences(codes[0]).strip()
        v0=(await calc(first,1))['value'] if first else None
        k1=ev.resolve_math_conflict(prompt,fast,first,str(v0) if v0 is not None else '')[0]
        responses[key]=dict(answers,fast=fast,chosen=row['final'],k1=k1)
    return responses
async def main():
    m=ev.ROOT/'contracts/split_manifest.json';b=ev.ROOT/'benchmark/banks'
    qs={q.id:q for q in ev.public_questions('dev',m,b) if q.kind=='math'}
    stages=['p0_direct','ref_a3_k4','ref_b4_k4','m0_k4','m1_k4']
    with SandboxPool(1) as sb:
        predictions={stage:await replay(stage,qs,sb) for stage in stages}
    cards=dict(ev.read_dev('dev',m,b))
    report={}
    for stage,items in predictions.items():
        summary=Counter()
        by_decision=defaultdict(Counter)
        for key,r in items.items():
            def ok(y):return ev.grade(cards[key],str(y),None)[0]=='correct'
            for k in ('fast','chosen','previous','current','k1'):summary[k]+=int(ok(r.get(k,'')))
            summary['all_available']+=int(any(ok(a) for a in r.get('opts',[])+[r['fast'],r['chosen']]))
            summary['incomplete']+=int(bool(r.get('incomplete')))
            summary['changed_by_confidence']+=int(r.get('current')!=r['chosen'])
            summary['old_rescued']+=int(ok(r.get('previous','')) and not ok(r['chosen']))
            summary['old_lost']+=int(not ok(r.get('previous','')) and ok(r['chosen']))
            b0=by_decision[r.get('basis','incomplete')];b0['n']+=1
            for k in ('fast','current','chosen'):b0[k]+=int(ok(r.get(k,'')))
        report[stage]=dict(total=summary,decisions=by_decision)
        print(stage,summary,flush=True)
    (W/'summaries/math_replay.json').write_text(json.dumps(report,indent=2))
asyncio.run(main())
