"""Opt-in, question-local consistency checks."""
import asyncio
from collections import Counter
from dataclasses import replace
import io
from harness import v9
import re
import unicodedata
import uuid

from contracts import prompt_protocol as pp
from serving.backend import GenerationRequest
from harness.poem_anchor import fit_missing
from harness.visual_recheck import read_public_image


def active(session, flag, ms):
    return v9.trial(flag) and session.safe_remaining_ms() >= ms


def reverse_target(raw, skel):
    # A single blank clause followed by a visible clause encodes reverse completion.
    if skel.missing_count > 16 or re.search("下一句|后一句", raw):
        return ""
    body = "\n".join(skel.body_lines)
    match = re.search(r"(?:^|[，。！？；、,\n])\s*[_＿]+\s*[，。！？；、,\n]+\s*([\u3400-\u9fff]+)", body)
    if match and match[0].count("_") + match[0].count("＿") == skel.missing_count:
        return match[1]
    if re.search("上一句|前一句", raw):
        quoted = re.findall(r'["“「‘【]([\u3400-\u9fff]{1,16})[。！？ ，]?["”」’】]', raw)
        if len(quoted) == 1:
            return quoted[0]
        given = re.search(r"(?:上一句|前一句)[：:]\s*([\u3400-\u9fff]{2,16})$", raw)
        if given:
            return given[1]
    return ""


def overlap(pred, target):
    return sum((Counter(pred) & Counter(target)).values()) / max(len(pred), len(target))


async def poem(session, prompt, cap, target, count, clean):
    draws = await session.call_generate_many([
        GenerationRequest(prompt, max_tokens=cap, temperature=t) for t in (0., .4, .7, .7)
    ], max_inflight=4)
    original = draws[0]
    candidates = {}
    for i, result in enumerate(draws):
        chars = pp.strip_non_cjk(clean(result.text or "")) if result else ""
        line = fit_missing(session.state["prompt"], chars, count) if count else chars[:17]
        if line and len(line) > 16:
            line = None
        if line:
            candidates.setdefault(line, result)
        elif i == 0:
            return original
    budget = session.safe_remaining_ms()/1000 - .15
    if len(candidates) < 2 or budget <= 0:
        return original
    checks = await session.call_generate_many([
        GenerationRequest(pp.build_poem_prompt(line + "，" + "_" * len(target) + "。")
                          if count else f"[POEM]\n“{line}”的下一句是什么？只写下一句。",
                          max_tokens=max(24, len(target)*3)) for line in candidates
    ], max_inflight=4, timeout_s=budget)
    if any(not r or not r.text for r in checks):
        return original
    predictions = [pp.strip_non_cjk(clean(r.text)) for r in checks]
    if not all(predictions):
        return original
    scores = [(p == target, overlap(p, target)) for p in predictions]
    best = max(scores)
    if best[1] >= .75 and best > scores[0] and scores.count(best) == 1:
        return list(candidates.values())[scores.index(best)]
    return original


def views(data):
    from PIL import ImageEnhance, ImageOps
    im = read_public_image(data)
    w, h = im.size
    x, y = round(.04*w), round(.04*h)
    crop = im.crop((x, y, w-x, h-y))
    sharp = ImageEnhance.Sharpness(ImageOps.autocontrast(im)).enhance(1.3)
    for view in (crop, sharp):
        buf = io.BytesIO()
        view.save(buf, "PNG")
        yield buf.getvalue()


async def picture(session, request, clean):
    try:
        images = await asyncio.to_thread(lambda: list(views(request.image)))
    except (ValueError, OSError, SyntaxError):
        return await session.call_generate(request)
    requests = [request] + [replace(request, image=im, request_id=uuid.uuid4().hex)
                            for im in images]
    results = await session.call_generate_many(requests, max_inflight=3)
    votes = Counter()
    first = {}
    for result, weight in zip(results, (1.5, 1., 1.)):
        answer = clean(result.text or "") if result else ""
        if answer:
            key = unicodedata.normalize("NFKC", answer.splitlines()[0]).strip(" \t「」『』“”‘’\"'《》。").casefold()
            if key:
                votes[key] += weight
                first.setdefault(key, result)
    return first[votes.most_common(1)[0][0]] if votes else results[0]
