"""Opt-in student inference and output parsing. No cross-question state."""
import asyncio
import math
import os
import re

from contracts import prompt_protocol as pp
from harness.sandbox import check_ast_compliance
from serving.backend import GenerationRequest


def enabled(name):
    return os.getenv("V10_DEFAULT") == "1" and os.getenv("V10_" + name) == "1"


def deepen(kind):
    return ((kind == "arc" and (enabled("ARC_DEEP_TTA") or
                               (enabled("ARC_PURE_PROGRAM") and enabled("ARC_PROG_REPAIR"))))
            or (kind == "math" and enabled("MATH_CLEAN") and enabled("MATH_DEEP_CALC"))
            or (kind == "code" and enabled("CODE_DEEP_DEBUG")))


def active(session):
    return getattr(session, "own_answer_turn", False) and not session.opponent_active


PICTURE = "最后单独一行写答案：<最短核心词>，歇后语只写后半句。去掉称号、前缀、书名号和解释。"


def final_line(text):
    lines = text.rsplit("</think>", 1)[-1].strip().splitlines()
    if not lines or any("<think>" in line for line in lines):
        return ""
    label = re.compile(r"^\s*(?:最终答案|答案|修正答案|核心实体|核心词|谜底)\s*[:：是为]\s*")
    line = next((line for line in reversed(lines) if label.match(line)), lines[-1])
    return label.sub("", line).strip(" \t「」『』“”‘’\"'《》。")


def program_prompt(raw):
    prompt = pp.build_arc_program_prompt(raw)
    if enabled("ARC_PURE_PROGRAM"):
        return prompt.replace("仅输出 Python transform(grid) 函数。",
                              "首行写 [SIZE] HxW（预测测试输出高和宽），随后只写 Python 函数 def transform(grid): 实现适用于全部示例的变换。")
    return prompt


def program(text):
    if enabled("ARC_PURE_PROGRAM"):
        text = pp.strip_markdown_fences(text).strip()
        text = re.sub(r"^\[SIZE\]\s*\d+\s*[xX×]\s*\d+\s*\n", "", text)
    return pp.strip_markdown_fences(text)


async def cast_pair(session, result, names):
    image = session.state.get("image")
    if not image or session.opponent_active or session.safe_remaining_ms() < 2500:
        return None
    legal = sorted((n for n in names if not session.is_excluded(n)),
                   key=result.probs.get, reverse=True)
    if len(legal) < 2 or legal[0] != result.best_name:
        return None
    a, b = legal[:2]
    margin = result.probs[a] - result.probs[b]
    if not 0 <= margin < .12 or math.isclose(margin, .12, abs_tol=1e-12, rel_tol=0):
        return None
    gen = session.generation_id

    async def vote(x, y, index):
        prompt = f"[CAST]\n根据可见画面比较两位人物，仅选 A 或 B。\nA {x}\nB {y}\n" + pp.ANSWER_TRIGGER
        score = await session.call_score(prompt, pp.QWEN35_TOKEN_IDS["cast"][:2], image)
        return bool(score and len(score.probs) == 2 and score.probs[index] > score.probs[1-index])

    try:
        votes = await asyncio.wait_for(asyncio.gather(vote(a,b,1), vote(b,a,0),
                                                      return_exceptions=True), 1.0)
    except asyncio.TimeoutError:
        return None
    if (votes == [True, True] and session.is_current(gen) and not session.opponent_active
            and session.state.get("image") is image and not session.is_excluded(b)):
        return b


async def riddle(session, sandbox, prompt):
    gen = session.generation_id
    prompt += ("\n二选一：字谜、谐音直接写答案：短答案。计数、时钟、间隔、交换、称重等逻辑题"
               "可只写一个 ```python 代码块，模拟过程，最后赋值 result = 简短答案，末行用 ``` 结束。")
    try:
        reply = await asyncio.wait_for(
            session.call_generate(GenerationRequest(prompt, max_tokens=256)),
            min(4., session.safe_remaining_ms()/1000 - .65))
    except asyncio.TimeoutError:
        return None
    if not reply or not session.is_current(gen) or session.opponent_active:
        return None
    text = reply.text.rsplit("</think>", 1)[-1].strip()
    if "<think>" in text:
        return None
    block = re.fullmatch(r"```python\s*\n(.*?)\n\s*```", text, re.S | re.I)
    if block:
        code = block[1].strip()
        if not re.search(r"(?m)^result\s*=(?!=)", code):
            return None
        timeout = min(1., session.safe_remaining_ms()/1000 - .15)
        if timeout <= 0 or check_ast_compliance(code):
            return None
        out = await asyncio.to_thread(sandbox.eval_math_calc, code, timeout)
        if out.get("status") != "done" or not session.is_current(gen) or session.opponent_active:
            return None
        value = out.get("result")
        if type(value) not in (int, float, str):
            return None
        text = str(int(value) if isinstance(value, float) and value.is_integer() else value)
    if "`" in text or "=" in text or "\n" in text:
        return None
    answer = final_line(text)
    return answer if 0 < len(answer) <= 48 else None
