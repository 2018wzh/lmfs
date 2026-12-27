"""Optional within-item tiebreak for unsupported numeric answers.
Never expands already supported fast answers or previous verified decisions.
Requires either order-invariant evidence or an independently evaluated new AST.
"""
from __future__ import annotations
import asyncio,math,time
from decimal import Decimal,InvalidOperation
from contracts import prompt_protocol as pp
from harness import v10
from harness import math_guard,trace_log
from harness.math_tail import collect
from harness.math_fusion import canonical_ast_signature
from serving.backend import GenerationRequest
def eligible(res,fast):
    classes=res.get('clusters')or []
    if not fast or not res.get('conflict')or res.get('facts_verified'):return
    if any(c['has_fast']or math_guard.numeric_equal(str(c['value']),fast) for c in classes):return
    shape=tuple(c['distinct_asts']for c in classes)
    if shape not in ((2,2),(1,1,1),(1,1,1,1)):return
    if float(res.get('confidence',1))>=.70:return
    values=[]
    for c in classes:
        value=math_guard.strict_numeric(str(c['value']))
        if not value or len(value)>24 or not math.isfinite(float(value)):return
        if any(math_guard.numeric_equal(value,v)for v in values):return
        values.append(value)
    return values
def exact_match(v,values):
    try:
        hits=[i for i,x in enumerate(values) if Decimal(v)==Decimal(x)]
    except (InvalidOperation,TypeError,ValueError):return
    if len(hits)==1:return hits[0]
async def review(session,res,fast,deadline,evaluate,outputs,mode):
    values=eligible(res,fast)
    if not values:return res
    gen=session.generation_id
    image=session.state.get('image')
    question=session.state.get('prompt')
    start=time.monotonic()
    aborted=set(session.aborted_request_ids)
    def valid():
        return (session.is_current(gen) and not session.opponent_active and not session.state.get('hint')
             and session.state.get('image')is image and session.state.get('prompt')==question
             and not set(session.aborted_request_ids).difference(aborted))
    def left():return min(deadline-time.monotonic(),session.safe_remaining_ms()/1000-.12)
    def done(reason,pick=None,**kw):
        if pick is not None and (not valid() or left()<.01 or session.is_excluded(values[pick])):
            reason='obsolete';pick=None
        trace_log.emit('tie_review',strategy=mode,original=res.get('source'),decision=reason,accepted=pick is not None,
            cluster=pick,total=len(values),ms=round(1000*(time.monotonic()-start),2),remaining_ms=round(left()*1000,2),**kw)
        if pick is None:return res
        return dict(res,chosen=values[pick],source='review_'+mode,valid=True,confidence=.81)
    if not valid() or not question or any(session.is_excluded(t) for t in values):return done('obsolete')
    if left()<.18:return done('reserve')
    async def reversed_orders():
        candidates=values.copy()
        if len(candidates)<4:candidates.append(fast)
        if len(candidates)<4:candidates.append('None of these')
        assert len(candidates)==4
        async def score(order):
            choices='\n'.join(chr(65+i)+'. '+num for i,num in enumerate(order))
            q=pp.build_math_choice_prompt(question,choices)
            reply=await session.call_score(q,pp.QWEN35_TOKEN_IDS['math_choice'],image)
            if reply is None:return
            p=list(map(float,reply.probs))
            if len(p)!=4 or not all(0<=v<=1 for v in p)or not math.isclose(sum(p),1,abs_tol=1.e-5):return
            ranked=sorted(range(4),key=p.__getitem__,reverse=True)
            i=ranked[0]
            return order[i],p[i],p[i]-p[ranked[1]]
        tasks=[asyncio.create_task(score(order))for order in [candidates,candidates[::-1]]]
        try:
            votes=await asyncio.wait_for(asyncio.gather(*tasks),min(.60,max(.02,left()-.04)))
        finally:
            for task in tasks:
                if not task.done():task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
        if not all(votes)or votes[0][0]!=votes[1][0]or votes[0][0]not in values:return None
        a=min(v[1]for v in votes);gap=min(v[2]for v in votes)
        if a>=.6 and gap>=.28:return values.index(votes[0][0])
    async def solve():
        if left()<.8:return None
        cap=448 if v10.enabled("MATH_CLEAN") else min(160,max(72,int((left()-.26)*96)))
        hints=['Identify the requested quantity. Express each given measurement as a variable with the right unit and verify the formula. Output short executable Python ending in result.',
              '独立复算，核对题目所求、单位及边界条件。只用原图条件，末行赋值给 result，只输出可执行的简短 Python 代码。']
        reqs=[GenerationRequest(pp.build_math_calc_prompt(question+'\n'+h),max_tokens=cap,temperature=t,image=image)
              for h,t in zip(hints,(0.,.25))]
        for j,r in enumerate(reqs):
            trace_log.emit('calc_link',slot=4+j,request=r.request_id,view='full',limit=cap,temperature=r.temperature,
                    prompt_sha=trace_log.digest(r.prompt))
        returned=await collect(session,reqs,min(deadline-.11,time.monotonic()+left()-.12),{})
        if not valid():return
        seen={canonical_ast_signature(pp.strip_markdown_fences(t).strip())for t in outputs if t}
        support=set()
        for i,r in enumerate(returned):
            if not valid() or left()<.06:break
            branch=dict(source=f'CALC{4+i}',temperature=reqs[i].temperature,structured=False)
            if not r or r.finish_reason=='length':
                trace_log.emit('math_branch',**branch,status='missing'if not r else 'truncated');continue
            code=pp.strip_markdown_fences(r.text).strip()
            sig=canonical_ast_signature(code)
            branch.update(ast_hash=trace_log.digest(sig),code_hash=trace_log.digest(code))
            if not code or sig in seen:
                trace_log.emit('math_branch',**branch,status='duplicate'if code else 'empty');continue
            seen.add(sig)
            seconds=min(.30,left()-.025)
            if seconds<.02:break
            try:
                x=await asyncio.wait_for(evaluate(code,seconds),timeout=seconds)
                v=math_guard.calc_numeric(x.get('value'))
            except asyncio.CancelledError:raise
            except Exception:
                trace_log.emit('math_branch',**branch,status='exec_error');continue
            if not v or math_guard.is_redundant_degrees(code,fast,v,question)or math_guard.is_suspicious_precision_loss(code,fast,v,question):
                trace_log.emit('math_branch',**branch,status='guarded');continue
            j=exact_match(v,values)
            trace_log.emit('math_branch',**branch,status='support'if j is not None else 'novel',cluster=j)
            if j is not None:support.add(j)
            if math_guard.numeric_equal(v,fast):return
        if len(support)==1:return support.pop()
    try:
        if mode=='vote':
            v=await reversed_orders()
            return done('ordered_agreement' if v is not None else 'abstain',v)
        s=await solve()
        if mode=='both' and s is not None:
            if not valid()or left()<.18:return done('reserve')
            if await reversed_orders()!=s:return done('disagreement')
        return done('program_support'if s is not None else 'no_support',s)
    except asyncio.CancelledError:raise
    except asyncio.TimeoutError:return done('deadline')
    except Exception as error:return done('error',error_type=type(error).__name__)
