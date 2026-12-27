"""Bounded, observable reasoning steps. Uses the same deployed student and shared scheduler."""
from __future__ import annotations
import asyncio,os,time,re
from dataclasses import replace
from decimal import Decimal
from contracts import prompt_protocol as pp
from harness import math_guard,trace_log
from harness.math_tail import collect
from harness.math_fusion import canonical_ast_signature
from harness.visual_recheck import review_view,note

def enabled():return os.getenv('V71_FLEX')=='1'
def cap_for_time(seconds,rate,ceiling):
    proposal=int(max(0.,seconds-.45)*max(24,min(150,rate))*.84)
    return min(ceiling,max(48,proposal//16*16))
def complex_math(text):
    return bool(re.search(r'路径|矩阵|最少|排列|网格|概率|组合|递推|表面积|棋盘|邻接|最[大小]|转移|grid|shortest|arrange|matrix|adjacent cells|steps|probabilit|maximum|minimum|surface area|paths?|transfer',text,re.I))
def picture_instruction(text):
    if '歇后语' in text and any(t in text for t in ('下半','后半','后句','下一句')):
        return '仅给出题目要的后半句。先辨认前半句的情境，不能复述前半句。'
    if '姓名' in text or '人名' in text:return '只输出人物本名，不要写称号、动作或物品。'
    if '城市' in text:return '只给城市名。'
    return '结合全图的位置、字形、数量和否定关系，只写符合题意的短答。'

def needs_picture_zoom(text,answer):
    # Do not add a second description of a scene that needs global interpretation.
    return (not answer or answer in text or
            bool(re.search(r'字形|小字|读音|谐音|人名|姓名|歇后语|细节|标记',text)))

async def math_paths(session,reqs,specs,fast,deadline,eval_calc):
    """Keep slot identities and partial results. Early exit requires three-way exact agreement."""
    assert len(reqs)==len(specs)==4
    began=time.monotonic(); gen=session.generation_id
    image=session.state.get('image');prompt=session.state.get('prompt','')
    initial_hint=session.state.get('hint')
    limit=set(session.aborted_request_ids)
    out=[None]*4; used=[];used_caps=[];view=False
    fixed=os.getenv("V72_FIXED")=="1"
    original=os.getenv("V72_ORIGINAL")=="1"
    plan="untouched"
    def room():return min(deadline-time.monotonic(),session.safe_remaining_ms()/1000)
    def current():
        return (session.is_current(gen) and not session.opponent_active and
                session.state.get('image') is image and session.state.get('hint')==initial_hint and
                session.state.get('prompt','')==prompt and not set(session.aborted_request_ids).difference(limit))
    def finish(mode,reason):
        for i,s in enumerate(specs):
            if i not in used:s['skipped']=True
        if not current():out[:]=[None]*4;mode='cancelled'
        trace_log.emit("branch_plan",fixed=fixed,original=original,view=plan,reason=reason,
                       skipped=[i for i in range(4) if i not in used])
        note(session,'flex_budget' ,task='math',mode=mode,reason=reason,slots=used,limits=used_caps,
             received=sum(x is not None for x in out),zoom=view,
             ms=round(1000*(time.monotonic()-began),1),left_ms=round(1000*room()))
        return out
    async def run(numbers,end):
        detail={}
        if not current() or end-time.monotonic()<.13:return []
        from harness import v10
        if v10.enabled("MATH_CLEAN"):
            for i in numbers:
                reqs[i] = replace(reqs[i], max_tokens=448)
        used.extend(numbers);used_caps.extend(reqs[i].max_tokens for i in numbers)
        for i in numbers:
            req=reqs[i]
            trace_log.emit("calc_link",slot=i,request=req.request_id,view="zoom" if i==2 and view else "full",
                           limit=req.max_tokens,temperature=req.temperature,prompt_sha=trace_log.digest(req.prompt))
        results=await collect(session,[reqs[i] for i in numbers],end,detail)
        for i,r in zip(numbers,results):
            if r is not None:out[i]=r.text
        return results
    if room()<.42 or not current():return finish('fast','short_deadline')
    hard=complex_math(prompt)
    if room()<1.10:
        reqs[0]=replace(reqs[0],max_tokens=cap_for_time(room(),95,128))
        await run([0],deadline)
        return finish('single','short_deadline')
    first_end=min(deadline-.25,began+max(1.,room()*.65))
    if hard and room()>3.20:reqs[0]=replace(reqs[0],max_tokens=224)
    elif room()<2.4:
        for i in (0,1):reqs[i]=replace(reqs[i],max_tokens=cap_for_time(room(),92,144))
    early=await run([0,1],first_end)
    from harness import v9
    if v9.enabled("MATH_CALC_RETRY") and current():
        retry = await v9.retry(session, early, deadline-.8, eval_calc)
        if retry:
            out[next(i for i,r in enumerate(early) if v9.incomplete(r))] = retry
    if not current():return finish('cancelled','obsolete')
    support=set(); values=[];cut=False; rates=[]
    for r in early:
        if r is None:continue
        if r.finish_reason=='length':cut=True;continue
        duration=getattr(r,'elapsed_ms',0) or 0
        if duration>0 and len(r.token_ids)>=16:rates.append(len(r.token_ids)*1000/duration)
        if room()<.52:break
        code=pp.strip_markdown_fences(r.text).strip()
        if not code:continue
        try:
            sig=canonical_ast_signature(code)
            budget=min(.36,room()-.38)
            if budget<.04 or not current():break
            res=await asyncio.wait_for(eval_calc(code,budget),budget)
            value=math_guard.calc_numeric(res.get('value'))
            if not value:continue
            values.append(value)
            if fast and Decimal(fast)==Decimal(value) and not session.is_excluded(value):
                support.add(sig)
        except asyncio.CancelledError:raise
        except Exception:continue
    if not current():return finish('cancelled','obsolete')
    if len(support)==2 and not cut:return finish('verified','two_scripts_and_fast')
    if room()<.72:return finish('bounded','time_reserve')
    why='truncated' if cut else 'missing' if len(values)<2 else 'conflict' if len(set(values+[fast]))>1 else 'duplicate'
    n=1 if room()<1.45 else 2
    chosen=[2,3] if n==2 else [2]
    ceiling=224 if (cut or hard) else 160
    rate=sum(rates)/len(rates) if rates else 110.
    # Freeze the decision before any crop work. The prompt is byte-identical in both cells.
    seconds=room()
    limits=[160 if fixed else cap_for_time(seconds,rate,ceiling if i==2 else 160) for i in chosen]
    if not fixed and os.getenv("V74_MINIMUM")=="1":
        # A cap only, never an extension of the request deadline.
        limits=[max(128,x) for x in limits]
    eligible=bool(image and seconds>=1.1)
    trace_log.emit("trigger",slots=chosen,limits=limits,reason=why,support=len(support),hard=hard,cut=cut,
                   available_ms=round(seconds*1000,2),rate=round(rate,3),eligible=eligible)
    plan="no_image" if not image else "short_deadline"
    if eligible:
        instruction=("Read the full image first. If there is a second panel, it is a magnified detail of the same image. "
                     "Never count it twice. Recheck the labels and use the observed quantities as Python variables. "
                     "Compute only the quantity requested.")
        reqs[2]=replace(reqs[2],prompt=pp.build_math_calc_prompt(prompt+'\n'+instruction))
        plan="original_only"
        if not original:
            focused=await review_view(session,'math',why,deadline)
            if not current():return finish('cancelled','obsolete')
            plan="unavailable"
            if focused:
                img,_=focused
                reqs[2]=replace(reqs[2],image=img)
                view=True;plan="zoom"
    for i,cap in zip(chosen,limits):
        reqs[i]=replace(reqs[i],max_tokens=cap)
    second=await run(chosen,deadline)
    if view:note(session,'visual_result',task='math',status='ok' if second and second[0] is not None else 'no_return',
                 request=reqs[2].request_id)
    return finish('deep' if n==2 else 'bounded',why)

def code_budget(specs,first,seconds):
    """Increase a single program after an incomplete fast answer. Cap speculative work near expiry."""
    if not enabled():return specs
    incomplete=bool(first and (not first.valid or first.meta.get('length_cut')))
    out=[]
    for i,s in enumerate(specs):
        cap=s.get('max_tokens',512)
        if seconds<1.5:cap=min(cap,128)
        elif seconds<2.7:cap=min(cap,256)
        elif i==0 and incomplete and cap==512 and seconds>=3.8:cap=640
        out.append(dict(s,max_tokens=cap))
    return out
