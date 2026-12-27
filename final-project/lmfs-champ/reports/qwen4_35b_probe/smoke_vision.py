#!/usr/bin/env python3
"""1-image multimodal smoke test against qengine --vision 1."""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:18080/v1/chat/completions"
MODEL = "qwen4-35b-a3b"
CARD_PATH = Path("/tmp/lmfs_qwen4_vision_probe/smoke_picture_card.json")


def gpu_status() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        )
        return out.strip()
    except Exception as exc:
        return f"nvidia-smi error: {exc}"


def main() -> None:
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    print(f"Testing card {card['id']} (kind={card['kind']}, mime={card['image_data_url'].split(';',1)[0]})")
    print(f"Prompt: {card['prompt'][:200]}")
    print("GPU before:\n" + gpu_status())

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": card["image_data_url"]}},
                    {"type": "text", "text": card["prompt"]},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        URL, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    data = json.loads(raw)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    print(f"\nElapsed: {elapsed_ms:.1f} ms")
    print(f"finish_reason: {choice.get('finish_reason')}")
    print(f"usage: {json.dumps(usage)}")
    print(f"content: {content!r}")
    print(f"reasoning_len: {len(reasoning)} preview: {reasoning[:300]!r}")
    print("GPU after:\n" + gpu_status())
    assert content.strip() or reasoning.strip(), "Empty response!"
    assert "image omitted" not in content.lower(), "Model reported image omitted!"
    print("SMOKE_VISION_OK")


if __name__ == "__main__":
    main()
