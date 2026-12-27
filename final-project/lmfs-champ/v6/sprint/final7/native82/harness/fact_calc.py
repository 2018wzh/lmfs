"""Optional bounded numeric verification from a transcription of the current image."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
import re
import time
import unicodedata

from harness import trace_log
from harness.math_guard import strict_numeric
from serving.backend import GenerationRequest


@dataclass(frozen=True)
class Task:
    kind: str
    shape: tuple[int, int] | None = None

    def limit(self, transposed=False):
        if self.kind == "angle":
            return 16
        if self.shape is None:
            return 160
        h, w = self.shape
        # Brackets, separators, at most two digits per cell, and room for EOS.
        width = 2 if self.kind == "percent" else 3
        return min(160, 8 + width*h*w + 2*(w if transposed else h))


def classify(prompt: str) -> Task | None:
    """Require the requested quantity and every assumption of the selected rule."""
    if not isinstance(prompt, str) or len(prompt) > 1200:
        return None
    p = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())

    def has(pattern):
        return bool(re.search(pattern, p))

    if (p.count("?") > 1 or
            has(r"\b(?:not|except|excluding|only if|if|after|before|without|instead|difference|"
                r"ratio|blocked|avoid|diagonally?|through|round(?:ed)?|nearest|radians?|"
                r"visible|exposed|surface|perimeter|unshaded|remaining)\b|"
                r"不含|除去|至少|至多|假设|如果|若|避开|经过|斜向|小数|四舍五入|弧度|表面积|可见|剩余")):
        return None
    # Boards with a subregion, a third colour, or a second requested operation
    # are intentionally unsupported, even if one of the basic terms occurs.
    if has(r"\b(?:first|last|middle|second)\s+(?:row|column)|\b(?:red|green|yellow|orange|purple)\b|"
           r"第.{1,3}[行列]|红色|绿色|黄色|紫色"):
        return None

    kinds = []
    if (has(r"\b(?:three|3) adjacent angles\b|[三3]个?相邻(?:的)?角")
            and has(r"\bstraight (?:line|angle)\b|平角|一条直线")
            and has(r"\b(?:what is|find|determine|calculate|solve for) (?:the (?:value|measure) of )?x\b|"
                    r"\bunknown angle\b|求(?:角|∠)?\s*x|x\s*(?:是|为|等于|的度数)")
            and not has(r"\d\s*x|x\s*[+\-*/=]|[+\-*/=]\s*x|[倍比]")):
        kinds.append("angle")
    if (has(r"\b(?:squares?|cells?)\b|方格|格子|小正方形")
            and has(r"\b(?:grid|rectangle|rectangular|equal area|same (?:area|size))\b|网格|矩形|长方形|等大|面积相同|行.{0,12}列")
            and has(r"\b(?:what|which) percent(?:age)?\b.{0,75}\bblue\b|"
                    r"\bpercentage\b.{0,20}\bblue (?:cells?|squares?)\b|蓝(?:色)?.{0,24}(?:百分之几|百分比|百分率|%|占比)")
            and not has(r"\b(?:white|non.blue|border|row percentage)\b.{0,14}\b(?:is|are|or|and)\b|非蓝|白格占")):
        kinds.append("percent")
    if (has(r"\bstacks? of unit cubes\b|\bunit cube stacks?\b|单位(?:小)?正方体|单位立方体")
            and has(r"\bheights?\b|高度|堆高")
            and has(r"\b(?:how many (?:unit )?cubes|total number of (?:unit )?cubes)\b|"
                    r"(?:共|总计|总共|一共).{0,12}(?:多少|几)|(?:正方体|立方体)总数")
            and not has(r"\b(?:tallest|shortest|higher|most|maximum|minimum|more|less|add|remove)\b|最高|最低|移走|增加")):
        kinds.append("stack")
    greatest = has(r"\b(?:largest|maximum|greatest) (?:possible )?(?:path )?sum\b|最大(?:路径)?(?:总)?和")
    least = has(r"\b(?:smallest|minimum|least) (?:possible )?(?:path )?sum\b|最小(?:路径)?(?:总)?和")
    if (greatest != least and has(r"\b(?:upper|top)[ -]left\b.*\b(?:lower|bottom)[ -]right\b|左上.*右下")
            and has(r"\b(?:right or down|down or right)\b|向?右或向?下|向?下或向?右")
            and has(r"\b(?:one|1) (?:cell|square|step|unit)\b|[一1]格")
            and has(r"\b(?:including|include|count|counting) (?:both )?(?:endpoints|"
                    r"(?:the )?start(?:ing)? and (?:the )?end(?:ing)? (?:cells|squares|points))\b|"
                    r"(?:含|计入|包括).{0,6}(?:起点和终点|起终点|首尾|两端)|起点和终点.{0,5}计入")
            and not has(r"\b(?:left or|or left|or up|jump|twice|repeat|obstacles?|walls?|must visit)\b|障碍|跳过")):
        kinds.append("max_path" if greatest else "min_path")
    if len(kinds) != 1:
        return None
    kind = kinds[0]
    if kind == "angle":
        return Task(kind)
    dims = [(int(h), int(w)) for h, w in re.findall(
        r"(?<!\d)(\d{1,3})\s*(?:x|×|by)\s*(\d{1,3})(?!\d)", p)]
    heights = re.findall(r"(\d+)\s*(?:rows?\b|行)", p)
    widths = re.findall(r"(\d+)\s*(?:columns?\b|列)", p)
    if heights or widths:
        if len(heights) != 1 or len(widths) != 1:
            return None
        dims.append((int(heights[0]), int(widths[0])))
    if len(set(dims)) > 1:
        return None
    shape = dims[0] if dims else None
    if shape:
        h,w = shape
        if not (2 <= h <= 12 and 2 <= w <= 15 and 2*h*w+h+2 <= 160):
            return None
    return Task(kind, shape)


def request(task, image, second):
    if task.kind == "angle":
        order = "right to left" if second else "left to right"
        prompt = (f"Read the two printed angle labels from {order}. Omit x. "
                  "Return only a JSON array of the two integers in degrees. Do not calculate.")
    else:
        order = ("one column per array, columns left to right, cells top to bottom"
                 if second else "one row per array, rows top to bottom, cells left to right")
        encoding = ("Write 1 for each blue cell and 0 for each white cell."
                    if task.kind == "percent" else "Copy the printed integers. Ignore background colors.")
        prompt = (f"Transcribe the entire rectangular grid, {order}. {encoding} "
                  "Only a compact nested JSON array. Omit no cells. Do not calculate.")
    if os.getenv("V74_READER")=="1" and task.kind!="angle" and not second:
        detail="Use 1 for blue and 0 for white." if task.kind=="percent" else "Each printed number is one cell. Ignore shading."
        prompt="[CHECK]\nTranscribe the entire grid as a nested JSON array of integers, one array per row from top to bottom, cells left to right. "+detail+" Output only the array."
    return GenerationRequest(prompt, image=image, max_tokens=task.limit(second), temperature=0.0)


def parse(task, response, second):
    if (not response or getattr(response, "finish_reason", None) not in (None, "stop")
            or not isinstance(response.text, str) or len(response.text) > 1024):
        raise ValueError("incomplete")
    text=response.text
    if os.getenv("V74_READER")=="1":
        # Remove an exact enclosing Markdown code block only. No arbitrary payload recovery.
        match=re.fullmatch(r"\s*\x60{3}(?:json)?[ \t]*\r?\n(.+?)\r?\n\x60{3}\s*",text,re.S|re.I)
        if match:text=match[1]
    rows = json.loads(text)
    if type(rows) is not list:
        raise ValueError("array required")
    if task.kind == "angle":
        if len(rows) != 2 or any(type(x) is not int or not 0 < x < 180 for x in rows) or sum(rows) >= 180:
            raise ValueError("angle labels")
        return sorted(rows)
    if not 2 <= len(rows) <= 15 or type(rows[0]) is not list or not 2 <= len(rows[0]) <= 15:
        raise ValueError("shape")
    maximum = 1 if task.kind == "percent" else 99
    if any(type(r) is not list or len(r) != len(rows[0])
           or any(type(x) is not int or not 0 <= x <= maximum for x in r) for r in rows):
        raise ValueError("invalid cells")
    if second:
        rows = [list(col) for col in zip(*rows)]
    h, w = len(rows), len(rows[0])
    if h > 12 or 2*h*w+h+2 > 160 or (task.shape and task.shape != (h, w)):
        raise ValueError("dimensions")
    return rows


def compute(kind, facts):
    if kind == "angle":
        return str(180 - sum(facts))
    if kind == "stack":
        return str(sum(map(sum, facts)))
    if kind == "percent":
        p = Fraction(100*sum(map(sum, facts)), len(facts)*len(facts[0]))
        d = p.denominator
        for factor in (2, 5):
            while d % factor == 0:
                d //= factor
        if d != 1:
            raise ValueError("rounding unspecified")
        return strict_numeric(format(Decimal(p.numerator) / p.denominator, "f"))
    if kind not in ("max_path", "min_path"):
        raise ValueError("task")
    optimum = max if kind == "max_path" else min
    previous = []
    for row in facts:
        current = []
        for j, x in enumerate(row):
            current.append(x + optimum(previous[j:j+1] + current[-1:] or [0]))
        previous = current
    return str(previous[-1])


def supported(session, baseline, answer):
    for item in baseline.get("numeric_evidence") or []:
        if item.get("guard_flag") or not re.fullmatch(r"FAST|CALC\d+", str(item.get("source",""))):
            continue
        text = strict_numeric(str(item.get("value","")))
        if text and len(text) <= 32 and not session.is_excluded(text) and Decimal(text) == Decimal(answer):
            return True
    return False


async def propose(session, baseline_result) -> dict:
    """Require a second source. Never give the reader candidate values or task IDs."""
    if os.getenv("V7_MATH_FACTS") != "1":
        return baseline_result
    started = time.monotonic()
    generation = session.generation_id
    prompt = session.state.get("prompt")
    image = session.state.get("image")
    task = classify(prompt)
    calls = 0

    def finish(reason, result=None):
        trace_log.emit("math_facts", decision=reason, kind=task.kind if task else None, calls=calls,
                       elapsed_ms=round((time.monotonic()-started)*1000, 2))
        return baseline_result if result is None else result

    def fresh():
        return (session.is_current(generation) and not session.state.get("hint")
                and session.state.get("prompt") == prompt and session.state.get("image") is image
                and not getattr(session, "opponent_active", False))

    if task is None or not image or not fresh():
        return finish("ineligible")
    confidence = float(baseline_result.get("confidence", 0))
    if (not math.isfinite(confidence) or confidence >= .85 or baseline_result.get("facts_verified")
            or baseline_result.get("source") in ("fast_plus_multi_calc_agree", "multi_calc_consensus")
            or any(c.get("distinct_asts", 0) >= 2 and c.get("has_fast")
                   for c in baseline_result.get("clusters") or [])):
        return finish("protected")
    deadline = started + min(1.2, session.safe_remaining_ms() / 1000 - .10)

    async def read(second):
        nonlocal calls
        remaining = min(deadline - time.monotonic(), session.safe_remaining_ms()/1000 - .10)
        if remaining < .12 or not fresh():
            raise asyncio.TimeoutError
        calls += 1
        response = await asyncio.wait_for(session.call_generate(request(task, image, second)), remaining)
        if not fresh() or time.monotonic() >= deadline or session.safe_remaining_ms() <= 0:
            raise asyncio.TimeoutError
        return parse(task, response, second)

    try:
        primary = await read(False)
        answer = compute(task.kind, primary)
        if not answer or session.is_excluded(answer):
            return finish("excluded")
        if supported(session, baseline_result, answer):
            method = "candidate"
        else:
            if await read(True) != primary:
                return finish("disagreement")
            method = "readback"
        if not fresh() or time.monotonic() >= deadline or session.is_excluded(answer):
            return finish("stale")
    except asyncio.TimeoutError:
        return finish("timeout")
    except (ValueError, ArithmeticError, TypeError, RecursionError):
        return finish("invalid")
    except Exception:
        return finish("backend_error")
    # Preserve all original evidence, including dissent. This is not a new CALC vote.
    return finish(method, dict(baseline_result, chosen=answer, valid=True, facts_verified=True,
                               source="facts_" + method, confidence=.80))
