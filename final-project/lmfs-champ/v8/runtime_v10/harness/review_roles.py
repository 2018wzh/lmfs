"""Budgeted same-model checks. Only a current public prompt and this item's proposed outputs are used."""

from __future__ import annotations
import re
from contracts import prompt_protocol as pp


def code_roles(specs, base, incumbent, signature):
    out = [dict(s) for s in specs]
    if re.fullmatch("[A-Za-z_]\\w{0,62}", signature):
        for item in out:
            if item["tag"] != "T2":
                continue
            stem = item["prompt"].partition("请写出3条")[0]
            if stem == item["prompt"]:
                continue
            item["prompt"] = (
                stem
                + "构造三条能区分常见错误实现的合法输入，检查重复、相邻边界或输出顺序。逐条核对正确输出。每行只写一条 assert "
                + signature
                + "(...) == 预期值，参数和预期值均为字面量。不要浮点数、导入或解释。\n"
                + pp.ANSWER_TRIGGER
            )
    return out
