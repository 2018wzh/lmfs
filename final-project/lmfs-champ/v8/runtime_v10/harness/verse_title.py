"""Parametric title mediation. No vocabulary of poem names, texts, lookup or ID routing here."""

from contracts import prompt_protocol as pp
from .poem_anchor import matching_fills, hints
from .solvers import _clean_output
from serving.backend import GenerationRequest


def infer_title(fragment):
    return (
        "[POEM]\n《诗经》请根据片段“"
        + fragment
        + "”回答完整篇名，按部类·分节·篇名书写，保留间隔号，只给一行。"
    )


def full_prompt(name):
    return "[POEM]\n《诗经》完整背诵《" + name + "》。从篇首连写全篇汉字，不要篇名和标点。"


def normalize_name(name):
    first = _clean_output(name).split("\n")[0].strip(" 《》")
    parts = first.split("·")
    if len(first) <= 40 and len(parts) == 3 and all((p and p == pp.strip_non_cjk(p) for p in parts)):
        return first
    return None


async def title_lane(session, source, add, trace, *, ambiguous=None):
    parts = hints(source)
    remaining = session.safe_remaining_ms() / 1000
    if not parts or remaining <= 0.4:
        return
    gen = session.generation_id
    starts = [GenerationRequest(infer_title(c), max_tokens=36, stop=("\n",)) for c in parts[:1]]
    result = await session.call_generate_many(
        starts, timeout_s=min(1.5, remaining - 0.35), max_inflight=2
    )
    names = list(dict.fromkeys(filter(None, (normalize_name(r.text) for r in result if r and r.text))))
    trace.append(dict(title_queries=len(starts), distinct_names=len(names)))
    if not names or not session.is_current(gen):
        return
    remaining = session.safe_remaining_ms() / 1000
    if remaining <= 0.22:
        return
    requests = [GenerationRequest(full_prompt(n), max_tokens=340) for n in names]
    candidates = await session.call_generate_many(
        requests, timeout_s=min(3.2, remaining - 0.15), max_inflight=2
    )
    if not session.is_current(gen):
        return
    for i, r in enumerate(candidates):
        if r is None:
            trace.append(dict(title_lane=True, branch=i, reason="no_reply"))
            continue
        fills = matching_fills(source, _clean_output(r.text))
        trace.append(
            dict(
                title_lane=True,
                branch=i,
                aligned=len(fills) == 1,
                matches=len(fills),
                finish=r.finish_reason,
            )
        )
        if len(fills) == 1:
            add(next(iter(fills)), "title" + str(i))
        elif fills and ambiguous is not None:
            ambiguous.append(fills)
