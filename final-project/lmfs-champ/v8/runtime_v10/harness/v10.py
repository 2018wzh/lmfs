"""Production student inference and output parsing. No cross-question state."""

import re
from contracts import prompt_protocol as pp


def deepen(kind):
    return kind in ("arc", "code")


def active(session):
    return getattr(session, "own_answer_turn", False) and (not session.opponent_active)


def final_line(text):
    lines = text.rsplit("</think>", 1)[-1].strip().splitlines()
    if not lines or any(("<think>" in line for line in lines)):
        return ""
    label = re.compile("^\\s*(?:最终答案|答案|修正答案|核心实体|核心词|谜底)\\s*[:：是为]\\s*")
    line = next((line for line in reversed(lines) if label.match(line)), lines[-1])
    return label.sub("", line).strip(" \t「」『』“”‘’\"'《》。")


def program_prompt(raw):
    prompt = pp.build_arc_program_prompt(raw)
    return prompt.replace(
        "仅输出 Python transform(grid) 函数。",
        "首行写 [SIZE] HxW（预测测试输出高和宽），随后只写 Python 函数 def transform(grid): 实现适用于全部示例的变换。",
    )


def program(text):
    text = pp.strip_markdown_fences(text).strip()
    text = re.sub("^\\[SIZE\\]\\s*\\d+\\s*[xX×]\\s*\\d+\\s*\\n", "", text)
    return pp.strip_markdown_fences(text)
