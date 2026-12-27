"""Adaptive native responses; independent evidence and the live session retain final authority."""
from __future__ import annotations
from harness.v8 import on
import os,re,math,time,asyncio
from decimal import Decimal, InvalidOperation
from harness import math_guard,trace_log
from harness.native_turn import examine
def active(kind=None):
    return os.getenv('V82_ON','1' if (kind=="math" and on("MATH_V2")) or (kind=="picture" and on("PIC_V2")) else '0')=='1' 
def settings(session,kind,hard=False):
    can_see=kind in ('math','picture')and bool(session.state.get('image'))
    view=can_see and os.getenv('V82_VIEW')=='1'
    policy='pick' if os.getenv('V82_PICK')=='1'else 'free'
    long=os.getenv('V82_LONG')=='1'
    reserve=.40 if kind=='math' else .60
    remaining=session.safe_remaining_ms()/1000-reserve
    max_time=(3.9 if long else 2.55)if kind=='math'else (2.75 if long else 1.75)
    seconds=min(remaining,max_time)
    upper=(384 if long else 224) if hard else (256 if long else 160)
    if kind=='riddle':upper=min(upper,144)
    cap=max(32,min(upper,16*int(max(.1,seconds-(.34 if view else .18))*100/16)))
    return view,policy,seconds,cap
async def solve(session,kind,hard,why):
    view,policy,seconds,cap=settings(session,kind,hard)
    if seconds<.62 or session.state.get('hint')or session.opponent_active or session.is_purged or session.excluded_answers:
        trace_log.emit('native_route',subject=kind,reason='state_or_deadline',requested=False)
        return None
    trace_log.emit('native_route',subject=kind,reason=why,requested=True,view=view,policy=policy,limit=cap,seconds=round(seconds,4))
    return await examine(session,kind,view,time.monotonic()+seconds,cap,policy=policy)
def same(a,b):
    try:return Decimal(str(a))==Decimal(str(b))
    except (InvalidOperation,TypeError,ValueError):return False
async def math(session,baseline,fast):
    # The original solver's 4 s generation cap remains separate from this optional review,
    # which can consume only the unused portion of the same public question clock.
    if not active("math"):return baseline
    reason=baseline.get('source','')
    cs=baseline.get('clusters')or []
    votes = sorted((c.get('distinct_asts', 0) for c in cs), reverse=True)
    deadlock = on("MATH_V2") and (not votes or (len(votes) >= 2 and votes[0] == votes[1]))
    if baseline.get('facts_verified') or reason in ('fast_plus_multi_calc_agree','multi_calc_consensus') or (not deadlock and not baseline.get('conflict')):
        trace_log.emit('native_route',subject='math',reason='verified',requested=False)
        return baseline
    gen=session.generation_id
    hard=not cs or len(cs)>2 or max((c.get('distinct_asts',0)for c in cs),default=0)<2
    result=await solve(session,'math',hard,'unresolved' if hard else 'conflicting_programs')
    if not result:return baseline
    if result.state!='closed'or not session.is_current(gen)or session.opponent_active:return baseline
    answer=math_guard.strict_numeric(result.answer or '')
    from harness.checks_v8 import numeric
    if not answer and on("MATH_V2") and re.fullmatch(r"[+-]?\d{1,12}/\d{1,12}",result.answer or ""):
        answer=numeric(result.answer)
    if not answer or len(answer)>32 or session.is_excluded(answer):
        trace_log.emit('native_decision',subject='math',decision='invalid')
        return baseline
    from harness.checks_v8 import backcheck
    if on("MATH_V2"):
        raw=result.answer if "/" in result.answer else answer
        if backcheck(session.state.get("prompt",""),raw):
            return dict(baseline,chosen=answer,source="native_backchecked",confidence=.94,valid=True,facts_verified=True)
        if deadlock:
            trace_log.emit("native_decision", subject="math", decision="native_deadlock")
            return dict(baseline, chosen=answer, source="native_deadlock", confidence=.80, valid=True)
        return baseline
    supported=[i for i,c in enumerate(cs)if same(answer,c.get('value'))]
    old=baseline.get('chosen')if baseline.get('valid')and (not fast or baseline.get('confidence',0)>=.7)else fast
    def emit(decision):
        trace_log.emit('native_decision',subject='math',decision=decision,support=supported,fast_agrees=same(answer,fast),
                       request=result.continuation or result.preview,after_view=result.after_view)
    # Confirmation is recorded without adding a second vote for the same candidate.
    if same(answer,old):
        emit('confirmed')
        return baseline
    # A low-confidence tie can be broken only by a matching executable result.
    # A supported, valid fast answer and a strong program majority are protected.
    weak=baseline.get('confidence',0)<.70 or not baseline.get('valid')
    if len(supported)==1 and weak and not any(c.get('has_fast')for c in cs):
        emit('selected')
        return dict(baseline,chosen=answer,source='native_supported',confidence=.80,valid=True)
    if not fast and not cs and not baseline.get('valid'):
        emit('only_valid')
        return dict(baseline,chosen=answer,source='native_fallback',confidence=.68,valid=True)
    emit('keep_verified'if supported else 'no_executable_support')
    return baseline
async def revise(session,kind,best,alternate):
    if not active(kind)or(kind=='riddle'and os.getenv('V82_TEXT')!='1'):return alternate
    gen=session.generation_id
    if alternate==best.answer and kind!='picture':return alternate
    if alternate==best.answer and not (kind=="picture" and active(kind) and on("PIC_V2")) and os.getenv('V82_WIDE')!='1':
        trace_log.emit('native_route',subject=kind,reason='two_short_answers_agree',requested=False)
        return alternate
    result=await solve(session,kind,False,'ambiguous_short_answer')
    if not result or result.state!='closed'or not session.is_current(gen)or session.opponent_active:return alternate
    s=(result.answer or '').strip().strip('「」“”《》"。')
    if not re.fullmatch(r"[\w·、， .+\-]{1,28}",s)or session.is_excluded(s)or s.startswith(('答案','谜底')):
        trace_log.emit('native_decision',subject=kind,decision='invalid')
        return alternate
    if s==best.answer:decision='confirmed'
    elif s==alternate:decision='supports_second'
    elif alternate==best.answer or not alternate:decision='new_proposal'
    else:decision='no_consensus'
    trace_log.emit('native_decision',subject=kind,decision=decision,request=result.continuation or result.preview,after_view=result.after_view)
    if kind=="picture" and on("PIC_V2"):return s
    if decision=='confirmed':return best.answer
    # A new proposal still faces both orderings of the pre-existing verifier.
    if decision=='new_proposal' and os.getenv('V82_WIDE')=='1':return s
    return alternate
