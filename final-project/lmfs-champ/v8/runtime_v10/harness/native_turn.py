"""Native Qwen chat path. At most one student-selected view in a single open reasoning segment.
The view token and transcript remain local to the current question and generation.
"""

from __future__ import annotations
import asyncio, io, math, time, hashlib, re
from dataclasses import dataclass
from PIL import Image
from harness import trace_log
from harness.visual_recheck import read_public_image
from serving.backend import GenerationRequest

VISION = "<|vision_start|><|image_pad|><|vision_end|>"
EOS = ("<|im_end|>", "<|endoftext|>")
CLOSE = 248069
OPEN = 248068
SITES = "ABCDEFGHI"
LOOK = "Inspect one region if it helps. The image is divided into nine overlapping views, A B C on top, D E F in the middle, G H I at the bottom. Use <zoom>letter</zoom> once or X to skip."


def task_prompt(q, kind, view):
    suffix = {
        "math": "Check the relevant measurements and arithmetic briefly. Give only the requested number as the final answer.",
        "picture": "简要检查图中字形和相对位置，最终只给题目要求的短答案。",
        "riddle": "简要核对题目限制，最终只给谜底。",
        "code": "Check the signature and a small example. The final answer must contain only runnable Python.",
        "arc": "Verify the rule on the examples. Return only the compact output grid.",
        "poem": "简要核验篇名和已给字，最终只填所缺汉字。",
    }[kind]
    return q.strip() + "\n" + (LOOK + "\n" if view else "") + suffix


def native_user(tok, text, image, enable=True):
    if "<|" in text or "<think>" in text or "</think>" in text:
        raise ValueError("unexpected role marker")
    content = ([dict(type="image")] if image else []) + [
        dict(type="text", text=("\n" if image else "") + text)
    ]
    rendered = tok.apply_chat_template(
        [dict(role="user", content=content)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable,
    )
    if not rendered.endswith("<|im_start|>assistant\n<think>\n" + ("" if enable else "\n</think>\n\n")):
        raise ValueError("unrecognized chat template")
    if rendered.count(VISION) != int(image):
        raise ValueError("unexpected vision slots")
    return rendered


def box(w, h, letter):
    if len(letter) != 1 or letter not in SITES:
        raise ValueError("invalid requested region")
    row, col = divmod(SITES.index(letter), 3)
    x = round(0.225 * col * w)
    y = round(0.225 * row * h)
    return (x, y, min(w, x + math.ceil(0.55 * w)), min(h, y + math.ceil(0.55 * h)))


def zoom(raw, letter):
    im = read_public_image(raw)
    cut = box(*im.size, letter)
    v = im.crop(cut)
    scale = min(2.4, 448 / max(v.size))
    if scale <= 0:
        raise ValueError("empty region")
    v = v.resize(tuple((max(1, round(x * scale)) for x in v.size)), Image.Resampling.LANCZOS)
    sink = io.BytesIO()
    v.save(sink, format="PNG", compress_level=1)
    return (sink.getvalue(), cut)


def follow(prefix, action):
    if len(action) != 1 or action not in SITES + "X" or (not prefix.endswith("<think>\n<zoom>")):
        raise ValueError("invalid action")
    return prefix + action + "</zoom>\n" + (VISION + "\n" if action != "X" else "")


def digest(b):
    if isinstance(b, str):
        b = b.encode()
    return hashlib.sha256(b).hexdigest()


def parse(tok, reply):
    if reply is None:
        return (None, "missing", 0, 0)
    ids = list(reply.token_ids)
    n = len(ids)
    if ids.count(CLOSE) != 1 or OPEN in ids:
        return (None, "no_unique_close", n, 0)
    j = ids.index(CLOSE)
    before = tok.decode(ids[:j], skip_special_tokens=True).strip()
    after = tok.decode(ids[j + 1 :], skip_special_tokens=True).strip()
    if not before:
        return (None, "empty_steps", j, n - j - 1)
    if not after:
        return (None, "empty_answer", j, n - j - 1)
    if reply.finish_reason != "stop":
        return (None, "truncated", j, n - j - 1)
    if any((s in after for s in ("<think>", "</think>", "<zoom>", "</zoom>", "<|"))):
        return (None, "malformed", j, n - j - 1)
    return (after, "closed", j, n - j - 1)


def native_body(model, prompt, image, uri, kwargs):
    if not isinstance(prompt, str) or not prompt.startswith("<|im_start|>user\n"):
        raise ValueError("invalid framing")
    args = dict(kwargs)
    args.update(model=model, add_special_tokens=False)
    if "structured_outputs" not in args:
        stops = args.get("stop") or []
        if "</zoom>" in stops:
            args["include_stop_str_in_output"] = True
        args["stop"] = list(dict.fromkeys([*stops, *EOS]))
    if image is None:
        if VISION in prompt:
            raise ValueError("missing image")
        return ("/v1/completions", dict(args, prompt=prompt))
    images = image if isinstance(image, tuple) else (image,)
    if len(images) not in (1, 2) or prompt.count(VISION) != len(images):
        raise ValueError("wrong number of image inputs")
    segments = prompt.split(VISION)
    content = []
    for i, t in enumerate(segments):
        if t:
            content.append(dict(type="text", text=t))
        if i < len(images):
            content.append(dict(type="image_url", image_url=dict(url=uri(images[i]))))
    return (
        "/v1/chat/completions",
        dict(args, messages=[dict(role="user", content=content)], add_generation_prompt=False),
    )


@dataclass
class Observation:
    state: str
    answer: str | None = None
    thought_tokens: int = 0
    answer_tokens: int = 0
    action: str | None = None
    preview: str | None = None
    continuation: str | None = None
    milliseconds: float = 0.0
    forwarded: bool = False
    view_box: tuple | None = None
    limit: int = 0
    first_tokens: int = 0
    policy: str = "plain"
    after_view: bool = False
    original_sha: str | None = None
    view_sha: str | None = None

    def measurements(self):
        return {k: v for k, v in vars(self).items() if k != "answer"}


async def examine(session, kind, view, deadline, cap=192, policy="free"):
    start = time.monotonic()
    gen = session.generation_id
    state = session.state
    image = state.get("image") or None
    q = state.get("prompt", "")
    hint = state.get("hint")
    tiles = tuple(state.get("tiles") or ())
    interrupted = set(session.aborted_request_ids)
    tok = getattr(session.backend, "tokenizer", None)
    r = Observation("not_started", limit=cap)

    def rem():
        return min(deadline - time.monotonic(), session.safe_remaining_ms() / 1000 - 0.1)

    def active():
        return (
            session.is_current(gen)
            and (not session.opponent_active)
            and (not session.is_purged)
            and ((session.state.get("image") or None) is image)
            and (session.state.get("prompt", "") == q)
            and (session.state.get("hint") == hint)
            and (tuple(session.state.get("tiles") or ()) == tiles)
            and (not set(session.aborted_request_ids).difference(interrupted))
        )

    def finish(status, answer=None):
        if not active() or rem() < 0:
            status = "obsolete"
            answer = None
        r.state = status
        r.answer = answer
        r.milliseconds = round((time.monotonic() - start) * 1000, 2)
        trace_log.emit("native_segment", kind_name=kind, **r.measurements())
        return r

    async def send(req):
        if not req.regex and "<think>" in req.prompt:
            from dataclasses import replace

            req = replace(req, ban_open=True)
        if rem() < 0.06 or not active():
            return
        return await asyncio.wait_for(session.call_generate(req), timeout=max(0.02, rem() - 0.025))

    if (
        not active()
        or hint
        or tok is None
        or (rem() < 0.22)
        or (kind not in ("math", "picture", "riddle", "code", "arc", "poem"))
    ):
        return finish("ineligible")
    view = bool(view and image and (kind in ("math", "picture")))
    try:
        prompt = native_user(tok, task_prompt(q, kind, view), bool(image))
        use = image
        if image:
            r.original_sha = digest(image)
        if view:
            if policy not in ("free", "pick", "optional"):
                raise ValueError("unknown action policy")
            r.policy = policy
            if policy == "free":
                first = prompt
                req = GenerationRequest(
                    first, image=image, max_tokens=cap, stop=("</zoom>",), native=True
                )
            else:
                first = prompt + "<zoom>"
                req = GenerationRequest(
                    first,
                    image=image,
                    max_tokens=1,
                    regex="[A-IX]" if policy == "optional" else "[A-I]",
                    native=True,
                )
            r.preview = req.request_id
            result = await send(req)
            if not active():
                return finish("obsolete")
            if result is None:
                return finish("missing_action")
            r.first_tokens = len(result.token_ids)
            emitted = result.text or ""
            if policy == "free":
                if "<zoom>" not in emitted:
                    answer, status, r.thought_tokens, r.answer_tokens = parse(tok, result)
                    return finish(status, answer)
                m = re.fullmatch("([^<>]{0,200})<zoom>([A-IX])</zoom>\\s*", emitted)
                if not m or result.finish_reason != "stop" or CLOSE in result.token_ids:
                    return finish("invalid_action")
                action = m[2]
                decoded = tok.decode(list(result.token_ids), skip_special_tokens=False)
                if emitted.rstrip() not in decoded:
                    return finish("unverified_action")
                prompt = first + emitted + "\n" + (VISION + "\n" if action != "X" else "")
            else:
                action = emitted.strip()
                if len(action) != 1 or action not in SITES + "X":
                    return finish("no_action")
                if (
                    len(result.token_ids) != 1
                    or tok.decode(result.token_ids, skip_special_tokens=True).strip() != action
                ):
                    return finish("unverified_action")
                prompt = follow(first, action)
            r.action = action
            if rem() < 0.25 or r.first_tokens + 8 >= cap:
                return finish("no_time")
            if action != "X":
                enlarged, box_used = await asyncio.wait_for(
                    asyncio.to_thread(zoom, image, action), timeout=min(0.3, max(0.03, rem() - 0.15))
                )
                if not active():
                    return finish("obsolete")
                use = (image, enlarged)
                r.view_box = box_used
                r.view_sha = digest(enlarged)
            trace_log.emit(
                "native_action",
                request=r.preview,
                region=action,
                policy=policy,
                first_prompt_sha=digest(first),
                action_sha=digest(emitted),
                prefix_preserved=prompt.startswith(first + emitted),
                images=2 if isinstance(use, tuple) else 1,
            )
        if rem() < 0.16 or not active():
            return finish("no_time")
        req = GenerationRequest(prompt, image=use, max_tokens=cap - r.first_tokens, native=True)
        r.continuation = req.request_id
        trace_log.emit(
            "native_resume",
            request=r.continuation,
            prior=r.preview,
            template_open=prompt.count("<think>") == 1 and "</think>" not in prompt,
            image_count=prompt.count(VISION),
            continued=bool(r.preview),
            limit=cap - r.first_tokens,
        )
        response = await send(req)
        if not active():
            return finish("obsolete")
        r.forwarded = isinstance(use, tuple) and response is not None
        answer, status, r.thought_tokens, r.answer_tokens = parse(tok, response)
        r.after_view = bool(r.forwarded and status == "closed" and (r.thought_tokens > 0) and answer)
        return finish(status, answer)
    except asyncio.CancelledError:
        finish("cancelled")
        raise
    except asyncio.TimeoutError:
        return finish("timeout")
    except Exception as e:
        trace_log.emit("native_failure", exception=type(e).__name__)
        return finish("error_" + type(e).__name__)
