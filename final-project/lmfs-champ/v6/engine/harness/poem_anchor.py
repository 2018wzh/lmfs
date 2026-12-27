"""Parametric verse recall. No poem text, metadata or retrieval index at runtime."""
from contracts import prompt_protocol as pp
import re

def recall_prompt(fragment):
    return "[POEM]\n《诗经》请背诵包含“"+fragment+"”的原诗。从篇首连写全篇汉字，不要篇名和标点。"

def hints(prompt):
    body="".join(pp.extract_poem_skeleton(prompt).body_lines)
    mask="".join(c for c in body if c in pp.UNDERSCORE_CHARS or pp.strip_non_cjk(c))
    spans=[s for s in re.split("[＿_]+", mask) if len(s)>=4]
    cues=[]
    if spans:
        for s in (spans[0][:8],spans[-1][-8:],max(spans,key=len)[:12],spans[-1][-4:]):
            if s not in cues:cues.append(s)
    return cues

def align(prompt,recalled):
    """Every revealed character must agree. Reject ambiguous and partial spans."""
    body="".join(pp.extract_poem_skeleton(prompt).body_lines)
    mask="".join(c for c in body if c in pp.UNDERSCORE_CHARS or pp.strip_non_cjk(c))
    known=[(i,c) for i,c in enumerate(mask) if c not in pp.UNDERSCORE_CHARS]
    if len(known)<4 or not mask:return None
    seq=pp.strip_non_cjk(recalled)
    matches=set()
    for j in range(len(seq)-len(mask)+1):
        if all(seq[j+i]==c for i,c in known):
            matches.add(''.join(seq[j+i] for i,c in enumerate(mask) if c in pp.UNDERSCORE_CHARS))
    return matches.pop() if len(matches)==1 else None
