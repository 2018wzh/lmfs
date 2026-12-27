"""Local vLLM HTTP client; shared connection pool, explicit selected-token scores."""
from __future__ import annotations

import asyncio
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


class VLLMBackend:
    def __init__(self, model: str, port: int = 8000, *, tokenizer=None, transport=None):
        self.model = model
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

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        for request_id in list(self._active):
            await self.cancel(request_id)
        await self.client.aclose()

    def _body(self, prompt, image, **kwargs):
        body = {"model": self.model, "temperature": 0, "add_special_tokens": False, **kwargs}
        if image is None:
            return "/v1/completions", body | {"prompt": prompt}
        prompt = prompt.removeprefix(IMAGE_MARKER)
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _image_uri(image)}},
            {"type": "text", "text": "\n" + prompt},
        ]}]
        return "/v1/chat/completions", body | {"messages": messages, "add_generation_prompt": False}

    async def _json(self, endpoint, body):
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
        endpoint, body = self._body(request.prompt, request.image, **payload)
        start = time.perf_counter()
        text, tokens, finish, first = [], [], None, None
        self._active[rid] = asyncio.current_task()
        self.request_count += 1
        try:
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
