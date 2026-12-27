"""Parametric title mediation. No vocabulary of poem names, texts, lookup or ID routing here."""
import re
from .poem_anchor import align, hints
from serving.backend import GenerationRequest

def infer_title(fragment):
    return "[POEM]\n《诗经》请根据片段“"+fragment+"”回答完整篇名，按部类·分节·篇名书写，保留间隔号，只给一行。"
def full_prompt(name):
    return '[POEM]\n《诗经》完整背诵《'+name+'》。从篇首连写全篇汉字，不要篇名和标点。'
def normalize_name(name):
    first=name.strip().split('\n')[0].strip(' 《》')
    if 3<=len(first)<=40 and re.fullmatch('[\u3400-\u9fff]+(?:·[\u3400-\u9fff]+){2}',first):
        return first
    return None

async def title_lane(session,source,add,trace):
    parts=hints(source)
    remaining=session.safe_remaining_ms()/1000
    if not parts or remaining<=.4:return
    gen=session.generation_id
    starts=[GenerationRequest(infer_title(c),max_tokens=36,stop=('\n',)) for c in parts[:2]]
    result=await session.call_generate_many(starts,timeout_s=min(1.5,remaining-.35),max_inflight=2)
    names=list(dict.fromkeys(filter(None,(normalize_name(r.text) for r in result if r and r.text))))
    if not names or not session.is_current(gen):return
    remaining=session.safe_remaining_ms()/1000
    if remaining<=.22:return
    requests=[GenerationRequest(full_prompt(n),max_tokens=340) for n in names]
    candidates=await session.call_generate_many(requests,timeout_s=min(3.2,remaining-.15),max_inflight=2)
    if not session.is_current(gen):return
    for i,r in enumerate(candidates):
        if r is None:continue
        aligned=align(source,r.text)
        trace.append(dict(title_lane=True,aligned=bool(aligned),finish=r.finish_reason))
        if aligned:add(aligned,'title'+str(i))
