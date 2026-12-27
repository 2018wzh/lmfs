#!/usr/bin/env python3
"""Read-only Dev-28 Vision-3 (+ cast_full control) probe for qwen4-35b-a3b on QEngine (--vision 1)."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "http://127.0.0.1:18080/v1/chat/completions"
MODEL = "qwen4-35b-a3b"
PROMPTS_PATH = Path("/tmp/lmfs_qwen4_vision_probe/dev28_vision_prompts.json")
OUT_PATH = Path("/tmp/lmfs_qwen4_vision_probe/preds.jsonl")
MAX_WORKERS = 2
TIMEOUT_S = 120
MAX_ETA_STOP_S = 900.0  # Abort cleanly if estimated total exceeds 15 min
MAX_TOKENS_BY_KIND = {
    "math": 2048,
    "picture": 1024,
    "cast": 1024,
    "cast_full": 1024,
}


def call_one(item: dict) -> dict:
    kind = item["kind"]
    max_tokens = MAX_TOKENS_BY_KIND[kind]
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": item["image_data_url"]}},
                    {"type": "text", "text": item["prompt"]},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    last_err = None
    for attempt in range(2):
        req = urllib.request.Request(
            URL,
            data=body_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                latency_ms = (time.perf_counter() - t0) * 1000.0
                data = json.loads(raw)
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                usage = data.get("usage") or {}
                return {
                    "id": item["id"],
                    "kind": kind,
                    "content": msg.get("content") or "",
                    "reasoning_content": msg.get("reasoning_content") or "",
                    "finish_reason": choice.get("finish_reason") or "",
                    "latency_ms": round(latency_ms, 2),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "max_tokens": max_tokens,
                    "error": None,
                }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                time.sleep(1.5)
                continue
            return {
                "id": item["id"],
                "kind": kind,
                "content": "",
                "reasoning_content": "",
                "finish_reason": "error",
                "latency_ms": round(latency_ms, 2),
                "prompt_tokens": None,
                "completion_tokens": None,
                "reasoning_tokens": None,
                "max_tokens": max_tokens,
                "error": last_err[:500],
            }
    return {
        "id": item["id"],
        "kind": kind,
        "content": "",
        "reasoning_content": "",
        "finish_reason": "error",
        "latency_ms": 0.0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "max_tokens": max_tokens,
        "error": str(last_err)[:500],
    }


def main() -> None:
    items = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    assert len(items) == 224, f"Expected 224 items, got {len(items)}"

    done_ids: set[str] = set()
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("id") and not rec.get("error"):
                    done_ids.add(rec["id"])
            except json.JSONDecodeError:
                pass

    todo = [x for x in items if x["id"] not in done_ids]
    print(
        f"Total={len(items)} already_done_clean={len(done_ids)} todo={len(todo)} workers={MAX_WORKERS}",
        flush=True,
    )
    if not todo:
        print("Nothing to do.", flush=True)
        return

    lock = threading.Lock()
    stop_event = threading.Event()
    t_start = time.perf_counter()
    completed = 0
    errors = 0

    with OUT_PATH.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {}
            it_iter = iter(todo)
            for _ in range(min(MAX_WORKERS, len(todo))):
                it = next(it_iter)
                futures[ex.submit(call_one, it)] = it

            while futures:
                done_futs = []
                for fut in as_completed(list(futures.keys())):
                    done_futs.append(fut)
                    break
                fut = done_futs[0]
                futures.pop(fut)
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed += 1
                    if rec.get("error"):
                        errors += 1
                    elapsed = time.perf_counter() - t_start
                    rate = completed / elapsed if elapsed > 0 else 0.0
                    eta = (len(todo) - completed) / rate if rate > 0 else 0.0
                    if completed % 16 == 0 or completed == len(todo) or completed == 8:
                        print(
                            f"[{completed}/{len(todo)}] elapsed={elapsed:.1f}s "
                            f"rate={rate:.2f}/s eta={eta:.1f}s errors={errors}",
                            flush=True,
                        )
                    if completed == 16 and (elapsed + eta) > MAX_ETA_STOP_S:
                        print(
                            f"ABORT_ETA_EXCEEDED: projected_total={elapsed+eta:.1f}s > {MAX_ETA_STOP_S:.0f}s "
                            f"per_item_avg={elapsed/completed:.2f}s",
                            flush=True,
                        )
                        stop_event.set()
                if not stop_event.is_set():
                    try:
                        nxt = next(it_iter)
                        futures[ex.submit(call_one, nxt)] = nxt
                    except StopIteration:
                        pass

    total_wall = time.perf_counter() - t_start
    print(f"DONE wall_s={total_wall:.2f} completed={completed} errors={errors} aborted={stop_event.is_set()}", flush=True)


if __name__ == "__main__":
    main()
