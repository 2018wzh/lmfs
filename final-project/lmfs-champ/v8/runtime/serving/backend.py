"""Local vLLM HTTP client; shared connection pool, explicit selected-token scores."""
from __future__ import annotations

import asyncio
import contextvars
from contextlib import asynccontextmanager, contextmanager, nullcontext
import os
import base64
import io
import json
import math
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
from harness.trace_log import observe
from contracts.prompt_protocol import PREFIXES, ANSWER_TRIGGER

from harness.v8 import on

_subject=contextvars.ContextVar("v8_subject",default=None)

@contextmanager
def subject_scope(kind):
    token=_subject.set(kind)
    try:yield
    finally:_subject.reset(token)

_expert = contextvars.ContextVar("v9_expert", default=None)

@contextmanager
def expert_scope(adapter):
    token = _expert.set(adapter)
    try:
        yield
    finally:
        _expert.reset(token)

def routes():
    if not on("LORA_ROUTE"):return {}
    mapping=json.loads(os.getenv("V8_LORA_MAP","{}"))
    if not isinstance(mapping,dict) or any(k not in {"cast","code","math","arc","poem","riddle","picture","object"}
        or (v is not None and (not isinstance(v,str) or not v.strip())) for k,v in mapping.items()):
        raise ValueError("Invalid V8_LORA_MAP")
    return mapping

def lora_args():
    """Launcher-side registration. Map names to local paths separately from routing."""
    names=sorted({a for a in routes().values() if a not in (None,"B")})
    from harness.v9 import trial
    cross = trial("CAST_CROSS_ENS") or trial("ARC_CROSS_BUDGET")
    if trial("CAST_CROSS_ENS"):
        names = sorted(set(names) | {"cast-v8", "cast-b02"})
    if trial("ARC_CROSS_BUDGET"):
        names = sorted(set(names) | {"arc-v9"})
    if not names:return []
    modules=json.loads(os.getenv("V8_LORA_MODULES","{}"))
    if len(names)>7 or any(not isinstance(modules.get(k),str) or not modules[k] for k in names):
        raise ValueError("Set V8_LORA_MODULES for all routed adapters (maximum seven)")
    return ["--enable-lora","--max-lora-rank",os.getenv("V8_LORA_RANK","32"),"--max-loras",str(max(4, len(names)) if cross else len(names)),"--lora-modules",
            *(f"{name}={modules[name]}" for name in names)]

IMAGE_MARKER = "<|vision_start|><|image_pad|><|vision_end|>\n"


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    image: bytes | str | None = None
    max_tokens: int = 128
    regex: str | None = None
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ignore_eos: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    stop: tuple[str, ...] | None = None
    native: bool = False
    ban_open: bool = False


@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str | None
    ttft_ms: float | None
    elapsed_ms: float


@dataclass(frozen=True)
class ChoiceScores:
    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    probs: tuple[float, ...]
    top1: int
    top2: int
    margin: float
    entropy: float
    elapsed_ms: float


@dataclass(frozen=True)
class SequenceScore:
    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    total_logprob: float
    length: int


@dataclass(frozen=True)
class SequenceScores:
    sequences: tuple[SequenceScore, ...]
    elapsed_ms: float


def _image_uri(image: bytes | str) -> str:
    if isinstance(image, str):
        if not image.startswith("data:image/") or ";base64," not in image:
            raise ValueError("Only embedded image data URIs are accepted")
        return image
    return "data:image/png;base64," + base64.b64encode(image).decode("ascii")


@dataclass(eq=False)
class _Ticket:
    first: bool
    long_code: bool
    wake: asyncio.Event = field(default_factory=asyncio.Event)


class _SharedGate:
    """One event loop, one backend per agent. Only HTTP work owns slots."""
    def __init__(self, peak):
        if peak not in (2, 3, 4):
            raise ValueError("LMFS_MAX_ACTIVE must be 2, 3 or 4")
        self.peak = peak
        self.active = set()
        self.waiting = []
        self.owners = set()
        self.closed = False
        self.context = contextvars.ContextVar("lmfs_request", default=(None, False, None))

    def _eligible(self, ticket):
        if len(self.active) >= self.peak:
            return False
        # Long code can borrow idle slots. An answer with no usable candidate
        # gets the next available slot, even behind two speculative requests.
        if on("FLEX_BUDGET"):
            # A speculative code batch must leave one slot for a first answer.
            if ticket.first:
                return True
            if len(self.active) >= self.peak - 1:
                return False
        if ticket.long_code or len(self.active) < 2:
            return True
        return ticket.first and not any(t.first for t in self.active)

    def _next(self):
        for first in (True, False):
            for ticket in self.waiting:
                if ticket.first == first and self._eligible(ticket):
                    return ticket
        return None

    @asynccontextmanager
    async def slot(self, long_code=False):
        if self.closed:
            raise RuntimeError("backend closed")
        deadline, first, batch = self.context.get()
        ticket = _Ticket(first, long_code)
        task = asyncio.current_task()
        self.owners.add(task)
        try:
            timeout = None if deadline is None else deadline - time.monotonic()
            if timeout is not None and timeout <= 0:
                raise TimeoutError("request deadline expired")
            async with asyncio.timeout(timeout):
                async with batch if batch is not None else nullcontext():
                    self.waiting.append(ticket)
                    while self._next() is not ticket:
                        await ticket.wake.wait()
                        ticket.wake.clear()
                    # A delayed event loop can resume waiters before the
                    # timeout callback. Check the absolute clock at dispatch.
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("request expired in queue")
                    self.waiting.remove(ticket)
                    self.active.add(ticket)
                    following = self._next()
                    if following:
                        following.wake.set()
                    yield
        finally:
            self.owners.discard(task)
            self.active.discard(ticket)
            if ticket in self.waiting:
                self.waiting.remove(ticket)
            following = self._next()
            if following:
                following.wake.set()

    async def close(self):
        self.closed = True
        tasks = self.owners - {asyncio.current_task()}
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class VLLMBackend:
    def __init__(self, model: str, port: int = 8000, *, tokenizer=None, transport=None):
        self._gate = (_SharedGate(int(os.getenv("LMFS_MAX_ACTIVE", "4")))
                      if os.getenv("LMFS_SHARED") == "1" else None)
        self.model = model
        self.routes = routes()
        self.tokenizer = tokenizer
        self.client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=httpx.Timeout(60, connect=5),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=16, keepalive_expiry=60),
            transport=transport, trust_env=False,
        )
        self._active: dict[str, asyncio.Task] = {}
        self._streams: dict[str, httpx.Response] = {}
        self.cancelled_requests: set[str] = set()
        self.request_count = 0
        self.ready = False

    @contextmanager
    def request_scope(self, deadline, first=False, batch=None):
        """Task-local metadata; child tasks inherit it and the trace frame."""
        gate = self._gate
        if gate is None:
            yield
            return
        outer, priority, limit = gate.context.get()
        if outer is not None:
            deadline = outer if deadline is None else min(outer, deadline)
        token = gate.context.set((deadline, first or priority, batch or limit))
        try:
            yield
        finally:
            gate.context.reset(token)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        if self._gate is not None:
            await self._gate.close()
        for request_id in list(self._active):
            await self.cancel(request_id)
        await self.client.aclose()

    def routed_model(self):
        adapter=_expert.get() or self.routes.get(_subject.get())
        return self.model if adapter in (None,"B") else adapter

    def _body(self, prompt, image, **kwargs):
        body = {"model": self.routed_model(), "temperature": 0, "add_special_tokens": False, **kwargs}
        if image is None:
            return "/v1/completions", body | {"prompt": prompt}
        prompt = prompt.removeprefix(IMAGE_MARKER)
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _image_uri(image)}},
            {"type": "text", "text": "\n" + prompt},
        ]}]
        return "/v1/chat/completions", body | {"messages": messages, "add_generation_prompt": False}

    async def _json(self, endpoint, body):
        async with self._gate.slot() if self._gate else nullcontext():
            self.request_count += 1
            response = await self.client.post(endpoint, json=body)
        response.raise_for_status()
        return response.json()

    @observe
    async def generate(self, request: GenerationRequest) -> GenerationResult:
        rid = request.request_id
        if rid in self._active:
            raise ValueError("Duplicate active request ID")
        payload = {
            "max_tokens": request.max_tokens,
            "stream": True,
            "request_id": rid,
            "return_token_ids": True,
            "ignore_eos": request.ignore_eos if request.regex is None else False,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.stop is not None:
            payload["stop"] = list(request.stop)
        if request.regex is not None:
            payload["structured_outputs"] = {"regex": request.regex}
        if request.ban_open:
            from harness.native_turn import OPEN
            payload["logit_bias"]={str(OPEN):-100}
        if request.native:
            from harness.native_turn import native_body
            endpoint,body=native_body(self.routed_model(),request.prompt,request.image,_image_uri,payload)
        else:
            endpoint, body = self._body(request.prompt, request.image, **payload)
        start = time.perf_counter()
        text, tokens, finish, first = [], [], None, None
        self._active[rid] = asyncio.current_task()
        try:
            slot = nullcontext()
            if self._gate is not None:
                long_code = request.max_tokens >= 256 and request.prompt.startswith(PREFIXES["code"])
                slot = self._gate.slot(long_code)
            async with slot:
                self.request_count += 1
                async with self.client.stream("POST", endpoint, json=body) as response:
                    self._streams[rid] = response
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        choices = json.loads(data).get("choices", [])
                        if not choices:
                            continue
                        choice = choices[0]
                        chunk = choice.get("text") if request.image is None else choice.get("delta", {}).get("content")
                        ids = choice.get("token_ids") or []
                        if first is None and (ids or chunk):
                            first = (time.perf_counter() - start) * 1000
                        tokens.extend(ids)
                        text.append(chunk or "")
                        finish = choice.get("finish_reason") or finish
            return GenerationResult(rid, "".join(text), tuple(tokens), finish, first,
                                    (time.perf_counter() - start) * 1000)
        finally:
            self._streams.pop(rid, None)
            self._active.pop(rid, None)

    async def cancel(self, request_id: str) -> None:
        task = self._active.get(request_id)
        if task is None:
            return
        self.cancelled_requests.add(request_id)
        stream = self._streams.get(request_id)
        if stream is not None:
            await stream.aclose()
        if task is not asyncio.current_task() and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, httpx.StreamError, httpx.TransportError):
                pass

    async def generate_many(
        self,
        requests: Sequence[GenerationRequest],
        *,
        deadline: float | None = None,
        max_inflight: int = 6,
    ) -> list[GenerationResult | None]:
        req_list = list(requests)
        if not req_list:
            return []
        sem = asyncio.Semaphore(max(1, int(max_inflight)))
        if self._gate is not None:
            # Register every child in generate before it queues on the batch
            # semaphore, so cancel(request_id) can reach queued streams too.
            with self.request_scope(deadline, batch=sem):
                children = []
                try:
                    for req in req_list:
                        children.append(asyncio.create_task(self.generate(req)))
                        if len(children) == self._gate.peak and len(req_list) > self._gate.peak:
                            # Start the first wave before scheduling the rest of a large batch.
                            await asyncio.sleep(0)
                    values = await asyncio.gather(*children, return_exceptions=True)
                except asyncio.CancelledError:
                    for child in children:
                        child.cancel()
                    await asyncio.gather(*children, return_exceptions=True)
                    raise
                return [None if isinstance(v, BaseException) else v for v in values]
        results: list[GenerationResult | None] = [None] * len(req_list)

        async def _run_one(idx: int, req: GenerationRequest) -> None:
            if deadline is not None and deadline - time.monotonic() <= 0:
                return
            try:
                async with sem:
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            return
                        gen_task = asyncio.create_task(self.generate(req))
                        try:
                            results[idx] = await asyncio.wait_for(asyncio.shield(gen_task), timeout=rem)
                        except asyncio.TimeoutError:
                            await self.cancel(req.request_id)
                            if not gen_task.done():
                                gen_task.cancel()
                            try:
                                await gen_task
                            except (asyncio.CancelledError, Exception):
                                pass
                            results[idx] = None
                        except asyncio.CancelledError:
                            await self.cancel(req.request_id)
                            if not gen_task.done():
                                gen_task.cancel()
                            try:
                                await gen_task
                            except (asyncio.CancelledError, Exception):
                                pass
                            raise
                        except Exception:
                            await self.cancel(req.request_id)
                            if not gen_task.done():
                                gen_task.cancel()
                            try:
                                await gen_task
                            except (asyncio.CancelledError, Exception):
                                pass
                            results[idx] = None
                    else:
                        results[idx] = await self.generate(req)
            except asyncio.CancelledError:
                await self.cancel(req.request_id)
                raise
            except Exception:
                await self.cancel(req.request_id)
                results[idx] = None

        tasks = [asyncio.create_task(_run_one(i, r)) for i, r in enumerate(req_list)]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for t in tasks:
                if not t.done():
                    t.cancel()
            for r in req_list:
                await self.cancel(r.request_id)
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return results

    @observe
    async def score(self, prompt, token_ids, image=None) -> ChoiceScores:
        ids = tuple(token_ids)
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise ValueError("At least two distinct explicit token IDs required")
        if not prompt.endswith("答案："):
            raise ValueError("Score prompt must end with fullwidth answer trigger")
        start = time.perf_counter()
        args = {"max_tokens": 1, "logprobs": 0 if image is None else True,
                "logprob_token_ids": list(ids), "return_tokens_as_token_ids": True}
        if image is not None:
            args["top_logprobs"] = 0
        endpoint, body = self._body(prompt, image, **args)
        choice = (await self._json(endpoint, body))["choices"][0]
        if image is None:
            returned = choice["logprobs"]["top_logprobs"][0]
        else:
            returned = {r["token"]: r["logprob"] for r in choice["logprobs"]["content"][0]["top_logprobs"]}
        try:
            logs = tuple(float(returned[f"token_id:{i}"]) for i in ids)
        except KeyError as exc:
            raise ValueError("Backend omitted an explicitly requested token ID") from exc
        if not all(math.isfinite(x) for x in logs):
            raise ValueError("Non-finite token logprob")
        weights = [math.exp(x - max(logs)) for x in logs]
        probs = tuple(w/sum(weights) for w in weights)
        order = sorted(range(len(ids)), key=probs.__getitem__, reverse=True)
        return ChoiceScores(ids, logs, probs, ids[order[0]], ids[order[1]],
                            probs[order[0]]-probs[order[1]],
                            -sum(p*math.log(p) for p in probs if p), (time.perf_counter()-start)*1000)

    @observe
    async def score_continuation(self, prompts, continuations, image=None) -> SequenceScores:
        if isinstance(prompts, str):
            prompts = [prompts]
        if isinstance(continuations, str):
            continuations = [continuations]
        if len(prompts) != len(continuations) or not prompts:
            raise ValueError("Expected equal nonempty prompt and continuation lists")
        if self.tokenizer is None:
            raise RuntimeError("Checkpoint tokenizer required for continuation boundaries")
        start = time.perf_counter()
        results = []
        for prompt, continuation in zip(prompts, continuations):
            prefix = self.tokenizer.encode(prompt, add_special_tokens=False)
            full = self.tokenizer.encode(prompt+continuation, add_special_tokens=False)
            if full[:len(prefix)] != prefix or len(full) <= len(prefix):
                raise ValueError("Continuation changes prompt token boundary or is empty")
            suffix = full[len(prefix):]
            endpoint, body = self._body(full if image is None else prompt+continuation, image,
                                        max_tokens=1, prompt_logprobs=0, return_token_ids=True)
            response = await self._json(endpoint, body)
            choice = response["choices"][0]
            rows = choice["prompt_logprobs"]
            returned_ids = choice.get("prompt_token_ids") or response.get("prompt_token_ids")
            if returned_ids is None or returned_ids[-len(suffix):] != suffix or len(rows) != len(returned_ids):
                raise ValueError("Continuation token boundary not confirmed")
            logs = tuple(float(row[str(tid)]["logprob"]) for row,tid in zip(rows[-len(suffix):],suffix))
            if not all(math.isfinite(x) for x in logs):
                raise ValueError("Non-finite continuation logprob")
            results.append(SequenceScore(tuple(suffix), logs, sum(logs), len(logs)))
        return SequenceScores(tuple(results), (time.perf_counter()-start)*1000)

    async def warmup(self, generation_prompts=None):
        from PIL import Image
        (await self.client.get("/health")).raise_for_status()
        self.ready = False
        timings = {}
        async def step(name, fn):
            t = time.perf_counter()
            result = await fn()
            timings[name] = (time.perf_counter()-t)*1000
            return result
        prompt = "[CAST]\nA 红 B 蓝 C 黄 D 绿 E 白 F 黑 G 紫 H 橙 I 灰\n答案："
        image = io.BytesIO()
        Image.new("RGB",(384,384),"red").save(image,format="PNG")
        await step("text_score", lambda: self.score(prompt, range(32,41)))
        await step("image_score", lambda: self.score(prompt, range(32,41), image.getvalue()))
        async def batch():
            prompts = generation_prompts or [f"{PREFIXES[kind]}\n{body}\n{ANSWER_TRIGGER}" for kind, body in (
                ("code", "写一个返回整数 17 的 Python 函数。"),
                ("arc_grid", "将网格 11 中的所有 1 替换为 2。"),
                ("poem", "补全虚构诗句：青云＿＿。"),
                ("riddle", "一加一等于几？"),
            )]
            if len(prompts) != 4:
                raise ValueError("Warmup requires four generation prompts")
            results = await asyncio.gather(*(self.generate(GenerationRequest(prompt, max_tokens=12)) for prompt in prompts))
            if any(not r.text or not r.token_ids for r in results):
                raise ValueError("Warmup generation empty")
        await step("bs4_generate", batch)
        await step("continuation", lambda: self.score_continuation("[POEM]\n请续写：","关关雎鸠在河之洲"))
        constrained = await step("arc_constraint", lambda: self.generate(GenerationRequest("[GRID]\n输出两行三位数字：",max_tokens=12,regex=r"[0-9]{3}\n[0-9]{3}")))
        import re
        if not re.fullmatch(r"[0-9]{3}\n[0-9]{3}", constrained.text):
            raise ValueError("ARC warmup constraint violation")
        self.ready = True
        return timings
