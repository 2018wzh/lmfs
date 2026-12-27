"""Optional numeric candidate verification, using only this question's public image and generated values."""
import asyncio
import math
from contracts import prompt_protocol as pp
from harness.math_guard import strict_numeric

def candidates(res):
    values=[]
    for entry in res.get("numeric_evidence",[]):
        if entry.get("guard_flag"):continue
        s=strict_numeric(str(entry.get("value","")))
        if not s or len(s)>26 or not math.isfinite(float(s)):continue
        if not any(math.isclose(float(s),float(prev),rel_tol=1e-7,abs_tol=1e-8) for prev in values):
            values.append(s)
    return values

async def vote(session,res):
    if not res.get("conflict") or session.state.get("hint") or not session.is_current(session.generation_id):
        return res
    vals=candidates(res)
    budget=min(1.,session.safe_remaining_ms()/1000.-.10)
    if budget<.12 or not 2<=len(vals)<=4:return res
    cue=vals+['None of these','Not enough information'][:4-len(vals)]
    prompts=[]
    for order in (cue,cue[2:]+cue[:2]):
        choices=' '.join(chr(65+j)+'. '+v for j,v in enumerate(order))
        prompts.append((pp.build_math_choice_prompt(session.state['prompt'],choices),order))
    async def one(pair):
        q,names=pair
        s=await session.call_score(q,pp.QWEN35_TOKEN_IDS['math_choice'],session.state.get('image'))
        if not s or len(s.probs)!=4:return None
        ranked=sorted(zip(s.probs,names),reverse=True)
        a,v=ranked[0]
        return v,float(a),float(a-ranked[1][0])
    pending=[asyncio.create_task(one(p)) for p in prompts]
    try:
        chosen=await asyncio.wait_for(asyncio.gather(*pending),timeout=budget)
    except Exception:
        return res
    finally:
        for task in pending:
            if not task.done():task.cancel()
        await asyncio.gather(*pending,return_exceptions=True)
    if None in chosen:return res
    a,b=chosen
    if a[0]!=b[0] or a[0] not in vals or min(a[1],b[1])<.6 or min(a[2],b[2])<.20:return res
    # Keep the conflict flag. Numeric answers are submitted until official help changes the contract.
    return dict(res,chosen=a[0],source='choice_crosscheck',confidence=.78,valid=True)
