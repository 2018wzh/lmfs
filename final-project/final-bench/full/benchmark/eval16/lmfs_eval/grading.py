"""Offline judging. Never execute model output inside the evaluator process."""
import asyncio
import ast
import json
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from practice import checks

def norm(s):
    s=unicodedata.normalize("NFKC",s).casefold().strip()
    return "".join(c for i,c in enumerate(s)
                   if c in '-+−' or (c=='.' and i+1<len(s) and s[i+1].isdigit())
                   or not (c.isspace() or unicodedata.category(c).startswith("P")))

def aliases(kind, ref):
    if kind == "object":
        ref = ref.split("。", 1)[0]
    if kind == "cast":
        first, _, rest = ref.partition("\n")
        ref = first.split("（", 1)[0] + "/" + rest.partition("：")[2]
    lines = []
    for line in ref.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = re.sub(r"^\s*(?:其他可接受写法|可接受答案|acceptable answers)\s*[:：]\s*", "", line, flags=re.I)
        lines.extend(line.split("/"))
    return {norm(x) for x in lines if norm(x)}

def valid_grid(g):
    return isinstance(g,list) and bool(g) and all(
        isinstance(r,list) and r and len(r)==len(g[0]) and
        all(type(v) is int and 0<=v<=9 for v in r) for r in g)

def poem_grade(ref, answer):
    """Local rubric: exact full text or all missing passages in order."""
    ref = ref.replace("\r\n", "\n").replace("\r", "\n").strip()
    title, _, body = ref.partition("\n待填部分\n")
    gap, sep, full = body.partition("\n完整原文\n")
    if not sep:
        return "review", "poem_reference"

    # Source erratum in the original dev02 bank, never applied to submissions.
    if title == "《国风·卫风·木瓜》":
        gap = gap.replace("投我以木李，报之以琼九。", "投我以木李，报之以琼玖。")
        full = full.replace("投我以木李，报之以琼九。", "投我以木李，报之以琼玖。")

    def verse(s):
        return "".join(ch for ch in s if not ch.isspace() and ch not in
                       "，。！？；、：,.!?;:《》“”‘’「」『』\"'")

    a, f, g = map(verse, (answer, full, gap))
    if not f or not g or g not in f:
        return "review", "poem_reference"
    if a == f:
        return "correct", "poem_full"
    if a == g:
        return "correct", "poem_gap"
    return "wrong", "poem_mismatch"

def grade(card, output, helped):
    k, ref, ans = card.kind, card.reference.strip(), output.strip()
    if not ans:
        return 'wrong','empty'
    if k == 'arc':
        try:
            got=json.loads(ans)
            if not valid_grid(got):
                return 'wrong','matrix_format'
        except (ValueError,RecursionError):
            return 'wrong','matrix_format'
        correct=got==json.loads(ref)
    elif k=='math':
        fmt=r"直接作答：([^\n]+)\n求助单选：([A-D])"
        m=re.fullmatch(fmt,ref)
        if not m:
            return 'review','reference_format'
        if helped:
            if not re.fullmatch('[a-dA-D]',ans):
                return 'wrong','letter_format'
            correct=ans.upper()==m[2]
        else:
            if not re.fullmatch(r'[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)',ans):
                return 'wrong','number_format'
            try:
                correct=Decimal(ans)==Decimal(m[1])
            except InvalidOperation:
                return 'review','reference_format'
    elif k=='poem':
        return poem_grade(ref, ans)
    elif k=='cast':
        correct=norm(ans) in aliases(k,ref)
        if not correct and ans not in card.prompt.split('候选名单：')[-1].split('。')[0].split('、'):
            return 'review','unknown_alias'
    elif k in ('picture','riddle'):
        if norm(ans) not in aliases(k,ref):
            return 'review','semantic_check'
        correct=True
    else:
        return 'review','manual'
    return ('correct','match') if correct else ('wrong','mismatch')


async def code_grade(source, ref, docker=False):
    source=source.strip()
    if source.startswith("```") and source.endswith("```"):
        source="\n".join(source.splitlines()[1:-1])
    if not source.strip():return 'wrong','empty_code'
    try:
        ast.parse(source)
    except (ValueError,SyntaxError,RecursionError):
        return 'wrong','syntax'
    tests=[s.strip() for s in ref.splitlines() if s.startswith('assert ')]
    if not tests or not docker:
        return 'review','code_not_executed'
    # No mounts, no credentials, no network, no pull. The starter worker checks each assertion.
    cmd=['docker','run','--rm','--pull=never','--network=none','--read-only',
         '--cap-drop=ALL','--security-opt=no-new-privileges','--user=65534:65534',
         '--memory=384m','--cpus=1','--pids-limit=24','-i','python:3.12-slim',
         'python','-ISB','-X','utf8','-c',
         'import signal; signal.alarm(5)\n'+checks.WORKER]
    try:
        proc=await asyncio.create_subprocess_exec(*cmd,stdin=-1,stdout=-1,stderr=-3)
        try:
            out,_=await asyncio.wait_for(proc.communicate(json.dumps([source,tests]).encode()),15)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if proc.returncode:
            return 'review','docker_or_worker_error'
        rows=json.loads(out)
        if not isinstance(rows,list) or len(rows)!=len(tests) or not all(
            isinstance(r,dict) and r.get('test')==s and type(r.get('passed'))==bool for r,s in zip(rows,tests)
        ):
            return 'review','bad_check_result'
        if any('PermissionError' in r.get('error','') or 'ImportError' in r.get('error','') for r in rows):
            return 'review','restricted_operation'
        passed=sum(x["passed"] for x in rows)
        return ('correct' if passed==len(rows) else 'wrong'), f'{passed}/{len(rows)}'
    except (OSError,ValueError,TimeoutError):
        return 'review','docker_unavailable'
