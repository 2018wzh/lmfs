import json,re,hashlib,collections,sys
from pathlib import Path as P
from eval import eval_dev as ev
from contracts import prompt_protocol as pp
assert hashlib.sha256(P(ev.__file__).read_bytes()).hexdigest()=='d0bca34973ce8da67ef76c6cb2e9e1e1bf536cea7f097d1f9d3084c747a9e652'
def strip_think_strict(text: str) -> str:
    s = (text or "").strip()
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1].strip()
    if "<think>" in s:
        return ""
    return s


def extract_text(kind: str, raw_content: str) -> str:
    s = strip_think_strict(raw_content)
    if not s:
        return ""

    if kind == "arc":
        # Prefer fenced json/text block, then last valid 2D int matrix via JSONDecoder
        blocks = re.findall(r"```(?:json|python|text)?\s*\n(.*?)```", s, flags=re.S | re.I)
        candidates = list(reversed(blocks)) + [s]
        dec = json.JSONDecoder()
        for cand in candidates:
            # Find all '[' starts from the end? No, scan forward and take last valid 2D int grid
            last_grid = None
            idx = 0
            while True:
                pos = cand.find("[", idx)
                if pos == -1:
                    break
                try:
                    obj, end = dec.raw_decode(cand[pos:])
                    if (
                        isinstance(obj, list) and obj
                        and all(isinstance(r, list) and r and len(r) == len(obj[0]) and all(type(c) is int for c in r) for r in obj)
                    ):
                        last_grid = obj
                        idx = pos + end
                        continue
                except json.JSONDecodeError:
                    pass
                idx = pos + 1
            if last_grid is not None:
                return json.dumps(last_grid, separators=(",", ":"))
        return s.strip()

    if kind == "code":
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.S | re.I)
        if blocks:
            # Prefer the last block containing 'def '
            for b in reversed(blocks):
                if re.search(r"^\s*def\s+\w+\s*\(", b, flags=re.M):
                    return b.strip("\r\n")
            return blocks[-1].strip("\r\n")
        m = re.search(r"((?:^(?:from|import)\s+.*\n)*^def\s+\w+\s*\(.*)", s, flags=re.M | re.S)
        if m:
            return m.group(1).strip("\r\n")
        return s.strip("\r\n")

    if kind == "poem":
        s2 = re.sub(r"^\s*```(?:text|markdown)?\s*\n(.*?)```\s*$", r"\1", s, flags=re.S | re.I).strip()
        s2 = re.sub(r"^(?:答案|谜底|答|诗句|原文|完整诗句|填入后|缺失部分)[：:\s]*", "", s2).strip()
        return s2

    if kind == "riddle":
        s2 = re.sub(r"^\s*```(?:text|markdown)?\s*\n(.*?)```\s*$", r"\1", s, flags=re.S | re.I).strip()
        s2 = re.sub(r"^(?:答案|谜底|答|猜|结果)[：:\s]*", "", s2).strip()
        # If multiple lines, check first non-empty line or strip trailing punctuation
        # Check for explicit "谜底：XXX" anywhere
        m = re.findall(r"(?:谜底|答案)[：:]\s*([^\n。；;]+)", s)
        if m:
            cand = m[-1].strip()
            cand = re.sub(r"^[\"'“”‘’《》*`]+|[\"'“”‘’《》*`。；;.!！]+$", "", cand).strip()
            if cand:
                return cand
        first_line = next((ln.strip() for ln in s2.splitlines() if ln.strip()), "")
        first_line = re.sub(r"^(?:谜底|答案|答)[：:\s]*", "", first_line).strip()
        first_line = re.sub(r"^[\"'“”‘’*`]+|[\"'“”‘’*`。!！]+$", "", first_line).strip()
        return first_line

    return s

def strip_markdown_and_prefix(s: str) -> str:
    s = s.strip()
    # Unwrap fenced code block if present
    blocks = re.findall(r"```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)```", s, flags=re.S)
    if blocks:
        s = blocks[-1].strip()
    # Take first non-empty line if multi-line after stripping bold/quotes
    s = s.replace("**", "").replace("__", "").strip()
    s = re.sub(r"^(?:答案|角色|结果|成语|人物|回答|最终答案)\s*[：:]\s*", "", s).strip()
    s = s.strip("`").strip()
    return s


def extract_math_number(s: str) -> str:
    # Check \boxed{...} first
    boxed = re.findall(r"\\boxed\{([^}]+)\}", s)
    if boxed:
        cand = boxed[-1].replace(",", "").replace("−", "-").strip()
        m = re.search(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", cand)
        if m:
            return m.group(0)
    cleaned = strip_markdown_and_prefix(s).replace(",", "").replace("−", "-")
    # Exact numeric string
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", cleaned):
        return cleaned
    # Remove trailing units / punctuation like °, %, 度, 个, 元, 。
    cleaned_first = cleaned.splitlines()[0].strip() if cleaned else ""
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:°|度|%|cm|m|km|个|元|人|只|天|小时|分钟|秒|平方.*|立方.*)?[.。!！]?", cleaned_first):
        m = re.match(r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))", cleaned_first)
        if m:
            return m.group(1)
    # Fallback: last numeric token in text
    nums = re.findall(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", cleaned)
    return nums[-1] if nums else cleaned


def extract_cast_candidate(s: str, card_prompt: str) -> str:
    cleaned = strip_markdown_and_prefix(s)
    if not cleaned:
        return ""
    candidates = pp.parse_cast_candidates(card_prompt)
    first_line = cleaned.splitlines()[0].strip().rstrip("。.!！,，")
    # Exact candidate match
    if first_line in candidates:
        return first_line
    # Letter A-I mapping (if prompt lists A./B./...)
    letter_m = re.fullmatch(r"(?:选项\s*)?([A-I])(?:[.)、）:：\s].*)?", first_line, flags=re.I)
    if letter_m:
        idx = ord(letter_m.group(1).upper()) - ord("A")
        if 0 <= idx < len(candidates):
            return candidates[idx]
    # Single unambiguous candidate substring match (check first line first, then full text)
    for text_to_scan in (first_line, cleaned):
        hits = [c for c in candidates if c and c in text_to_scan]
        if len(hits) == 1:
            return hits[0]
    return first_line


def extract_clean(kind: str, raw_content: str, card_prompt: str) -> str:
    s = strip_think_strict(raw_content)
    if not s:
        return ""
    if kind == "math":
        return extract_math_number(s)
    if kind in ("cast", "cast_full"):
        return extract_cast_candidate(s, card_prompt)
    if kind == "picture":
        cleaned = strip_markdown_and_prefix(s)
        first_line = cleaned.splitlines()[0].strip() if cleaned else ""
        # Strip trailing punctuation / parenthetical explanation
        first_line = re.sub(r"[。.!！]+$", "", first_line).strip()
        first_line = re.sub(r"\s*[（(].*$", "", first_line).strip()
        return first_line
    return strip_markdown_and_prefix(s)


def main(t):
 m=json.loads(P('bench/contracts/split_manifest.json').read_bytes())
 s=m['splits'];q={}
 assert len(set(s['dev']))==28 and set(s['dev']).isdisjoint(s['calib']+s['locked_holdout'])
 for b in s['dev']:
  raw=P(f'../w82/banks/{b}/cards.json').read_bytes()
  assert hashlib.sha256(raw).hexdigest()==m['bank_sha256'][b]
  for j,c in enumerate(json.loads(raw),1):q[f'bank-{b}-{j:02}']=c
 rows=list(map(json.loads,open('direct.jsonl' if t=='direct' else t+'/dev_v41_details.jsonl')))
 assert len(rows)==len(set(x['id'] for x in rows)) and set(x['id'] for x in rows)=={i for i,c in q.items() if t!='direct' or c['kind']!='object'}
 out=[]
 with ev.SandboxPool() as pool:
  for x in rows:
   i=x['id'];k=x['kind'];c=q[i];assert k==c['kind']
   if k=='object':continue
   a=x.get('answer',x.get('final'))
   b=extract_clean(k,a,c['prompt']) if k in ('picture','cast','math') else extract_text(k,a)
   g,r=ev.grade(c,a,pool) if t=='direct' else (x['final_grade'],x['final_reason'])
   h,u=ev.grade(c,b,pool) if b!=a else (g,r)
   out.append(dict(id=i,kind=k,answer=a,clean_answer=b,strict=g,reason=r,clean=h,clean_reason=u,ms=x['seconds']*1000 if t=='direct' else x['final_ms']))
 kinds='arc picture poem riddle math code cast'.split()
 assert collections.Counter(x['kind'] for x in out)==dict.fromkeys(kinds,56)
 stats=dict(dev=28,calib=0,holdout=0,seed=6101,n=len(rows),p95_ms=ev.percentile([x['ms'] for x in out] if t=='direct' else [x['final_ms'] for x in rows],.95),scored_p95_ms=ev.percentile([x['ms'] for x in out],.95))
 for key in ['strict','clean']:
  a=[sum(x['kind']==k and x[key]=='correct' for x in out) for k in kinds]
  stats[key]=dict(counts=dict(zip(kinds,a)),weighted=sum(n*w for n,w in zip(a,[20]*5+[30]*2))/56,review=sum(x[key]=='review' for x in out))
 P(t+'.graded.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out))
 P(t+'.summary.json').write_text(json.dumps(stats,indent=2))
 print(t,stats)
if __name__=='__main__':
 for t in sys.argv[1:]:main(t)
