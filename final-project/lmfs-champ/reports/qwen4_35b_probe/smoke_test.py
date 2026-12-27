#!/usr/bin/env python3
"""1-card smoke test for resident qwen4-35b-a3b QEngine on 127.0.0.1:18080."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:18080/v1/chat/completions"
MODEL = "qwen4-35b-a3b"


def call_api(payload: dict) -> tuple[int, dict | str, float]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            elapsed = time.perf_counter() - t0
            return resp.status, json.loads(body), elapsed
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        elapsed = time.perf_counter() - t0
        return e.code, body, elapsed
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return -1, f"{type(e).__name__}: {e}", elapsed


def summarize(label: str, status: int, res: dict | str, elapsed: float) -> None:
    print(f"\n=== {label} ===")
    print(f"status={status} wall_s={elapsed:.3f}")
    if not isinstance(res, dict):
        print(f"raw={str(res)[:1000]}")
        return
    choices = res.get("choices") or []
    usage = res.get("usage") or {}
    comp_tokens = usage.get("completion_tokens", 0) or 0
    tps = (comp_tokens / elapsed) if elapsed > 0 and comp_tokens > 0 else 0.0
    print(f"usage={json.dumps(usage, ensure_ascii=False)}")
    print(f"approx_tok_per_s={tps:.2f}")
    if choices:
        c0 = choices[0]
        msg = c0.get("message") or {}
        print(f"finish_reason={c0.get('finish_reason')}")
        print(f"message_keys={sorted(msg.keys())}")
        for k in sorted(msg.keys()):
            val = msg[k]
            if isinstance(val, str):
                print(f"message[{k!r}] (len={len(val)}): {val[:400]!r}")
            else:
                print(f"message[{k!r}]: {val!r}")
    else:
        print(f"response={json.dumps(res, ensure_ascii=False)[:1000]}")


def main() -> None:
    # 0. Check /v1/models
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/v1/models", timeout=10) as resp:
            print("=== /v1/models ===")
            print(resp.read().decode("utf-8", errors="replace"))
    except Exception as e:
        print(f"/v1/models error: {e}")

    # 1. Default mode
    p1 = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "1+1等于几？只输出数字。"}],
        "temperature": 0.0,
        "max_tokens": 256,
    }
    summarize("DEFAULT (no chat_template_kwargs)", *call_api(p1))

    # 2. enable_thinking: false
    p2 = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "1+1等于几？只输出数字。"}],
        "temperature": 0.0,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    summarize("chat_template_kwargs enable_thinking=False", *call_api(p2))


if __name__ == "__main__":
    main()
