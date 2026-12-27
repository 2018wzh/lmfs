"""Optional numeric candidate verification, using only this question's public image and generated values."""
import asyncio
import math
from contracts import prompt_protocol as pp
from harness import trace_log as audit
from harness.math_guard import numeric_equal, strict_numeric

def candidates(res):
    values=[]
    for entry in res.get("numeric_evidence",[]):
        if entry.get("guard_flag"):continue
        s=strict_numeric(str(entry.get("value","")))
        if not s or len(s)>26 or not math.isfinite(float(s)):continue
        if not any(numeric_equal(s,prev) for prev in values):
            values.append(s)
    return values

async def vote(session,res):
    generation = session.generation_id
    if not res.get("conflict") or session.state.get("hint") or not session.is_current(generation):
        return res
    # A dissenting vote is now observable even for strong consensus. Do not
    # expand optional overrides to those protected decisions.
    if res.get("source") in ("fast_plus_multi_calc_agree", "multi_calc_consensus"):
        audit.emit("math_vote", decision="protected_consensus")
        return res
    vals=[v for v in candidates(res) if not session.is_excluded(v)]
    budget=min(1.,session.safe_remaining_ms()/1000.-.10)
    if budget<.12 or not 2<=len(vals)<=4:
        audit.emit("math_vote", decision="budget" if budget<.12 else "candidate_count", count=len(vals))
        return res
    cue=vals+['None of these','Not enough information'][:4-len(vals)]
    prompts=[]
    # A half-rotation kept the two real candidates in the same relative order.
    for order in (cue,cue[::-1]):
        choices='\n'.join(chr(65+j)+'. '+v for j,v in enumerate(order))
        prompts.append((pp.build_math_choice_prompt(session.state.get('prompt',''),choices),order))
    async def one(pair):
        q,names=pair
        s=await session.call_score(q,pp.QWEN35_TOKEN_IDS['math_choice'],session.state.get('image'))
        if not s or len(s.probs)!=4:return None
        probs=[float(p) for p in s.probs]
        if not all(0<=p<=1 for p in probs) or not math.isclose(sum(probs),1.,abs_tol=1e-5):
            return None
        ranked=sorted(zip(probs,names),reverse=True)
        a,v=ranked[0]
        return v,float(a),float(a-ranked[1][0])
    pending=[asyncio.create_task(one(p)) for p in prompts]
    try:
        chosen=await asyncio.wait_for(asyncio.gather(*pending),timeout=budget)
    except Exception as exc:
        audit.emit("math_vote", decision="error", exception=type(exc).__name__)
        return res
    finally:
        for task in pending:
            if not task.done():task.cancel()
        await asyncio.gather(*pending,return_exceptions=True)
    if (None in chosen or not session.is_current(generation) or session.state.get("hint")
            or session.safe_remaining_ms() <= 0):
        audit.emit("math_vote", decision="unavailable")
        return res
    a,b=chosen
    agreed = a[0] == b[0] and a[0] in vals and not session.is_excluded(a[0])
    probability, margin = min(a[1],b[1]), min(a[2],b[2])
    accepted = agreed and probability >= .60 and margin + 1e-12 >= .20
    audit.emit("math_vote", decision="accepted" if accepted else "abstain", count=len(vals),
               agreed=agreed, probability=probability, margin=margin)
    if not accepted:return res
    # Keep the conflict flag. Numeric answers are submitted until official help changes the contract.
    confidence = max(.78, res.get("confidence", 0.)) if a[0] == res.get("chosen") else .78
    return dict(res,chosen=a[0],source='choice_crosscheck',confidence=confidence,valid=True)
