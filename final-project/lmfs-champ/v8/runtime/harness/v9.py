"""Opt-in V9 decisions. No mutable cross-question state."""
import ast
import asyncio
import os
import re
import time
from decimal import Decimal, InvalidOperation

from contracts import prompt_protocol as pp
from serving.backend import GenerationRequest


def enabled(name):
    return os.getenv("V9_DEFAULT", "0") == "1" and os.getenv("V9_" + name, "1") == "1"


def trial(name):
    """Screen new levers individually, even when older V9 defaults are active."""
    return enabled(name) and os.getenv("V9_" + name) == "1"


def length(prompt):
    digits = "一二三四五六七八九"
    sizes = {int(n) if n.isdigit() else digits.index(n.replace("两", "二")) + 1
             for n in re.findall(r"(?<![\d十几第])([1-9一二两三四五六七八九])\s*个?汉?字(?!母)", prompt)}
    return sizes.pop() if len(sizes) == 1 else None


def repair(answer, size):
    if not size or len(answer) == size:
        return answer
    core = re.sub(r"^(?:答案|谜底|人物|人名|成语)(?:是|为|[:：])\s*", "", answer)
    core = re.split(r"[（(，,。]", core)[0].strip(" 「」《》“”")
    return core if len(core) == size else ""


def examples(prompt):
    from harness.code_codet import extract_func_signature
    sig = extract_func_signature(prompt)
    if not sig:
        return []
    name, arity = sig
    tests = []
    pattern = (r"(?im)^[ \t]*(?:>>>|Example\s*\d*\s*[:：]|Input\s*[:：])\s*"
               r"(?:Input\s*[:：]\s*)?([^\n]+?)\s*(?:Output\s*[:：]|=>|->|==|\n)\s*([^\n]+)")
    for match in re.finditer(pattern, prompt):
        left, right = map(str.strip, match.groups())
        if max(len(left), len(right)) > 512 or name.startswith("_"):
            continue
        try:
            expr = left if re.match(re.escape(name) + r"\s*\(", left) else f"{name}({left})"
            call = ast.parse(expr, mode="eval").body
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == name and len(call.args) + len(call.keywords) == arity):
                continue
            if any(k.arg is None or k.arg.startswith("_") for k in call.keywords):
                continue
            args = [repr(ast.literal_eval(a)) for a in call.args]
            args += [f"{k.arg}={ast.literal_eval(k.value)!r}" for k in call.keywords]
            expected = ast.literal_eval(right)
            test = f"assert {name}({', '.join(args)}) == {expected!r}"
            if test not in tests:
                tests.append(test)
        except (SyntaxError, ValueError, TypeError, RecursionError):
            continue
        if len(tests) == 8:
            break
    return tests


async def pair(session, result, names):
    from harness.visual_recheck import review_view
    if not result.disagreement and result.margin >= .25:
        return None
    legal = sorted((n for n in names if not session.is_excluded(n)),
                   key=result.probs.get, reverse=True)
    if len(legal) < 2 or legal[0] != result.best_name or session.safe_remaining_ms() < 700:
        return None
    gen = session.generation_id
    image = session.state.get("image")
    tiles = tuple(session.state.get("tiles") or ())
    view = await review_view(session, "cast", "pair", time.monotonic() + .55)
    if not view:
        return None
    a, b = legal[:2]
    async def vote(x, y, index):
        prompt = f"[CAST]\n根据已揭示的放大局部识别人物，仅选 A 或 B。\nA {x}\nB {y}\n" + pp.ANSWER_TRIGGER
        score = await session.call_score(prompt, pp.QWEN35_TOKEN_IDS["cast"][:2], view[0])
        return bool(score and len(score.probs) == 2 and score.probs[index] - score.probs[1-index] >= .25)
    try:
        votes = await asyncio.wait_for(asyncio.gather(vote(a,b,1), vote(b,a,0)),
                                       min(.85, session.safe_remaining_ms()/1000 - .15))
    except asyncio.TimeoutError:
        return None
    if (all(votes) and session.is_current(gen) and not session.opponent_active
            and session.state.get("image") is image and tuple(session.state.get("tiles") or ()) == tiles
            and not session.is_excluded(b)):
        return b


def reverse_request(source, name):
    from harness.poem_anchor import _mask
    mask = _mask(source)
    match = re.fullmatch(r"[_＿]+([^_＿]{4,})", mask)
    if match:
        return GenerationRequest(f"[POEM]\n《诗经·{name}》请还原紧接“{match[1]}”之前的"
                                 f"{match.start(1)}个字，再原样续写引文。仅写连续汉字。",
                                 max_tokens=min(340, 3*len(mask)+8))


def incomplete(result):
    if not result or len(result.text.strip().split()) < 2:
        return False
    if result.finish_reason == "length":
        return True
    try:
        ast.parse(pp.strip_markdown_fences(result.text))
    except SyntaxError as exc:
        return any(t in exc.msg for t in ("never closed", "unexpected EOF", "unterminated")) or result.text.rstrip().endswith(("=", "+", "-", "*", "/"))
    return False


def agree(values):
    try:
        a, b = map(Decimal, map(str, values))
        return a.is_finite() and b.is_finite() and a == b
    except (InvalidOperation, ValueError):
        return False


async def retry(session, results, deadline, evaluate):
    room = min(deadline-time.monotonic(), session.safe_remaining_ms()/1000) - .45
    prompt = session.state.get("prompt", "")
    units = set(re.findall(r"平方厘米|平方米|厘米|千米|毫米|米|度|元|%|(?<![a-z])(?:cm|mm|km|m)(?:²|³)?\b", prompt))
    if room < 1.1 or len(units) != 1 or not any(map(incomplete, results)):
        return None
    unit = units.pop()
    async def run():
        requests = [GenerationRequest(pp.build_math_calc_prompt(prompt) + f"\n{hint}。仅两行：result = 数值表达式 和 print(result) # 单位（填所求单位符号）",
                                      image=session.state.get("image"), max_tokens=64)
                    for hint in ("直接计算", "独立换算后反推")]
        replies = await session.call_generate_many(requests, timeout_s=room*.8)
        codes = []
        for r in replies:
            if not r or r.finish_reason == "length":
                return None
            code = pp.strip_markdown_fences(r.text).strip()
            if not re.fullmatch(r"result\s*=\s*[^\n]+\nprint\(result\)\s*#\s*" + re.escape(unit), code):
                return None
            codes.append(code)
        from harness.math_fusion import canonical_ast_signature
        if len({canonical_ast_signature(c) for c in codes}) != 2:
            return None
        checked = await asyncio.gather(*(evaluate(c, min(.35, room/4)) for c in codes))
        if agree([c.get("value") for c in checked]):
            return codes[0]
    try:
        return await asyncio.wait_for(run(), room)
    except asyncio.TimeoutError:
        return None


def cast_mix(names, primary, second, blocked):
    from harness.cast_ensemble import combine_cast_orders
    if not primary or not second or min(primary.valid_orders, second.valid_orders) != 3:
        return primary or second
    orders = [{n: .55 * a[n] + .45 * b[n] for n in names}
              for a, b in zip(primary.per_shift_probs, second.per_shift_probs)]
    return combine_cast_orders(names, orders, blocked)


def remaining(session, cap):
    now = time.monotonic()
    return max(0., min(session.safe_remaining_ms() / 1000, cap - (now - getattr(session, "created_at", now))))


def math_majority(valid, clusters):
    from harness.math_guard import numeric_equal
    first = valid[0]["value"]
    if len(valid) >= 3 and all(numeric_equal(first, x["value"]) for x in valid[1:3]):
        return first
    return next((c["value"] for c in clusters if 2 * len(c["sources"]) > len(valid)), "")
