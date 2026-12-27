#!/usr/bin/env python3
"""W9-H1a V3 Code/Test/Math GPU4 Miner.

Mines sandbox-verified V3 RFT pools from clean w8_v25_full training datasets:
  - Phase `v25`:   Pass 1 on V2.5 merged_ep2_s080 (Greedy + high-T rescues + [CALC] multimodal).
  - Phase `base`:  Pass 2 on Qwen3.5-4B-Base (Greedy + T=0.5 on V2.5-failed + 1000 V2.5-passed).
  - Phase `harvest`: CPU-only deduplication, test synthesis, sampling, and audit JSON generation.

Safety:
  - Never prints or leaks benchmark bank cards; only builds normalized hashes to drop collisions.
  - Strictly uses contracts.prompt_protocol, harness.sandbox.SandboxPool, harness.code_codet.
  - Checkpoints every batch to JSONL for clean resumability.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import base64
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx

from contracts import prompt_protocol as pp
from harness.code_codet import extract_func_signature, filter_generated_asserts
from harness.sandbox import SandboxPool, check_ast_compliance

DEFAULT_DATASET_DIR = "/data/lmfs2026/wzhgjz/final_project/datasets/w8_v25_full"
DEFAULT_BANKS_DIR = "/data/lmfs2026/wzhgjz/final_project/benchmark/banks"
DEFAULT_OUT_DIR = "/data/lmfs2026/wzhgjz/final_project/datasets/v3_raw"
DEFAULT_BASE_MODEL = "/data/lmfs2026/base-models/Qwen3.5-4B-Base"
DEFAULT_V25_MODEL = "/data/lmfs2026/wzhgjz/final_project/runs/w8_v25_full_lr8e5_poem15/merged_ep2_s080"

HIGHT_TEMPS: tuple[float, ...] = (0.45, 0.70, 0.85, 0.95)
SEED = 20260401


def _norm_text(text: str) -> str:
    """Normalize text for strict leakage collision checks (lowercase, alnum+CJK only)."""
    s = (text or "").lower()
    s = re.sub(r"[\s\W_]+", "", s, flags=re.UNICODE)
    return s


def _sha256_text(text: str) -> str:
    return hashlib.sha256(_norm_text(text).encode("utf-8")).hexdigest()


def _extract_code_body_for_leakage(prompt: str) -> str:
    """Strip standard wrapper text so core problem statement collides across wrappers."""
    s = prompt or ""
    s = re.sub(r"^\[CODE\]\s*", "", s)
    s = re.split(r"要求实现的函数签名[:：]|请用 Python 3 标准库实现", s, maxsplit=1)[0]
    return _norm_text(s)


def _extract_poem_body_for_leakage(prompt: str) -> str:
    lines = []
    for ln in (prompt or "").splitlines():
        st = ln.strip()
        if not st or st in ("[POEM]", "答案："):
            continue
        if st.startswith("《诗经》") or "请按原序" in st or "只输出诗文" in st:
            continue
        lines.append(st)
    return re.sub(r"[^\u4e00-\u9fff＿_]+", "", "".join(lines))


def _extract_math_body_for_leakage(prompt: str) -> str:
    s = prompt or ""
    s = re.sub(r"^\[(MATH|CALC|CHOICE)\]\s*", "", s)
    s = re.split(r"只输出简短 Python|用 Python 标准库写可执行|只输出十进制数值|请按题意求解|仅输出一个", s, maxsplit=1)[0]
    return _norm_text(s)


def _extract_arc_body_for_leakage(prompt: str) -> str:
    s = prompt or ""
    # Extract all digit grids so JSON vs compact format collide reliably.
    digits = re.findall(r"\d+", s)
    return "".join(digits)


def load_benchmark_leakage_hashes(banks_dir: Path) -> dict[str, set[str]]:
    """Load ONLY normalized hashes of all 52 benchmark bank cards (never prints cards)."""
    hashes: dict[str, set[str]] = {
        "exact": set(),
        "code": set(),
        "poem": set(),
        "math": set(),
        "arc": set(),
    }
    bank_files = sorted(banks_dir.glob("*/cards.json"))
    for bf in bank_files:
        with bf.open("r", encoding="utf-8") as f:
            cards = json.load(f)
        if not isinstance(cards, list):
            continue
        for c in cards:
            kind = str(c.get("kind", "")).lower()
            prompt = str(c.get("prompt", ""))
            if not prompt:
                continue
            hashes["exact"].add(_sha256_text(prompt))
            if kind == "code":
                b = _extract_code_body_for_leakage(prompt)
                if len(b) >= 16:
                    hashes["code"].add(b)
            elif kind == "poem":
                b = _extract_poem_body_for_leakage(prompt)
                if len(b) >= 6:
                    hashes["poem"].add(b)
            elif kind == "math":
                b = _extract_math_body_for_leakage(prompt)
                if len(b) >= 16:
                    hashes["math"].add(b)
            elif kind == "arc":
                b = _extract_arc_body_for_leakage(prompt)
                if len(b) >= 20:
                    hashes["arc"].add(b)
    return hashes


def is_leaked(row: dict[str, Any], kind: str, hashes: dict[str, set[str]]) -> bool:
    prompt = str(row.get("prompt", ""))
    if _sha256_text(prompt) in hashes["exact"]:
        return True
    if kind == "code":
        b = _extract_code_body_for_leakage(prompt)
        if len(b) >= 16 and b in hashes["code"]:
            return True
    elif kind == "poem":
        b = _extract_poem_body_for_leakage(prompt)
        if len(b) >= 6 and b in hashes["poem"]:
            return True
    elif kind == "math":
        b = _extract_math_body_for_leakage(prompt)
        if len(b) >= 16 and b in hashes["math"]:
            return True
    elif kind == "arc":
        b = _extract_arc_body_for_leakage(prompt)
        if len(b) >= 20 and b in hashes["arc"]:
            return True
    return False


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_code_clean(raw_text: str, raw_prompt: str) -> tuple[str, bool]:
    """Extract executable Python source matching the prompt's target function."""
    text = (raw_text or "").strip("\r\n")
    if not text:
        return "", False
    # Try prompt_protocol directly if prompt ends with `def ...:`
    try:
        code, _, ast_ok = pp.extract_code_submission_with_meta(text, raw_prompt)
        if code and ast_ok:
            return code, True
    except ValueError:
        pass

    sig_info = extract_func_signature(raw_prompt)
    func_name = sig_info[0] if sig_info else None
    fenced = re.search(r"(?m)^\s*```(?:python|py)?[ \t]*\r?\n", text)
    if fenced:
        text = text[fenced.end():].split("```", 1)[0].rstrip("\r\n")
    text = re.sub(r"^答案[：:][ \t]*\r?\n?", "", text).lstrip("\r\n")
    if not text.strip():
        return "", False
    if func_name:
        cleaned, full_ok = pp._strip_trailing_toplevel_non_code(text, func_name)
        if full_ok:
            return cleaned, True
        isolated = pp._isolate_function_block(text, func_name)
        try:
            tree = ast.parse(isolated)
            has_target = any(isinstance(n, ast.FunctionDef) and n.name == func_name for n in tree.body)
            return isolated, has_target
        except (SyntaxError, ValueError):
            return isolated, False
    try:
        ast.parse(text)
        return text, True
    except (SyntaxError, ValueError):
        return text, False


def _norm_ast_hash(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    dumped = ast.dump(tree, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]


def _extract_calc_question(prompt: str) -> str:
    """Strip [CALC] prefix and trailing instruction to obtain raw question text."""
    s = (prompt or "").strip()
    s = re.sub(r"^\[CALC\]\s*", "", s)
    s = re.sub(r"\n?只输出简短\s*Python\s*代码.*$", "", s, flags=re.S)
    s = re.sub(r"\n?用\s*Python\s*标准库写可执行计算脚本.*$", "", s, flags=re.S)
    return s.strip()


def _numeric_equal(pred: Any, gold: Any) -> bool:
    if pred is None or gold is None:
        return False
    try:
        p = float(str(pred).strip().replace(",", ""))
        g = float(str(gold).strip().replace(",", ""))
    except (ValueError, TypeError):
        return str(pred).strip() == str(gold).strip()
    if not (math.isfinite(p) and math.isfinite(g)):
        return False
    return abs(p - g) <= max(1e-6, 1e-6 * abs(g))


def _load_image_data_url(dataset_dir: Path, rel_path: str) -> str | None:
    if not rel_path:
        return None
    p = dataset_dir / rel_path
    if not p.exists():
        return None
    data = p.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _build_codet_prompt(raw_prompt: str, func_name: str, mode: str) -> str:
    # Strip trailing training wrapper lines so prompt matches harness/code_codet.py cleanly.
    core = re.sub(r"^\[CODE\]\s*", "", raw_prompt).strip()
    core = re.sub(r"\n+请从头输出完整可执行.*$", "", core, flags=re.S).strip()
    core = re.sub(r"\n+答案：\s*$", "", core).strip()
    if mode == "normal":
        return (
            f"{pp.PREFIXES['code_test']}\n"
            f"题目：\n{core}\n\n"
            f"请写出3条常规单元测试，每行一条 `assert {func_name}(...) == ...`。\n"
            f"不要使用浮点精确相等，不要导入随机/时间/文件模块，不要解释。\n{pp.ANSWER_TRIGGER}"
        )
    return (
        f"{pp.PREFIXES['code_test']}\n"
        f"题目：\n{core}\n\n"
        f"请写出3条合法的边界单元测试（空值、单元素、负数或零等），每行一条 `assert {func_name}(...) == ...`。\n"
        f"不要使用浮点精确相等，不要导入随机/时间/文件模块，不要解释。\n{pp.ANSWER_TRIGGER}"
    )


def _is_edge_assert(line: str) -> bool:
    """Simple heuristic to prefer genuine edge-case asserts for the edge prompt."""
    return bool(
        re.search(
            r"\(\s*\)|''|\"\"|\[\s*\]|\{\s*\}|\(\s*0\b|\b0\s*[,)]|-\d+",
            line,
        )
    )


async def _gen_text_batch(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    prompts: list[str],
    *,
    temperature: float,
    max_tokens: int = 512,
    concurrency: int = 16,
    stop: list[str] | None = None,
) -> list[str]:
    sem = asyncio.Semaphore(concurrency)

    async def _one(prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0 if temperature == 0.0 else 0.95,
            "stop": stop or ["<|endoftext|>", "<|im_end|>"],
        }
        async with sem:
            for attempt in range(3):
                try:
                    resp = await client.post(url, json=payload, timeout=120.0)
                    resp.raise_for_status()
                    data = resp.json()
                    return str(data["choices"][0].get("text") or "")
                except Exception as exc:
                    if attempt == 2:
                        print(f"[WARN] text gen failed after 3 tries: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                        return ""
                    await asyncio.sleep(0.5 * (attempt + 1))
        return ""

    return await asyncio.gather(*(_one(p) for p in prompts))


async def _gen_mm_batch(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    items: list[tuple[str, str]],  # (prompt, image_data_url)
    *,
    temperature: float,
    max_tokens: int = 384,
    concurrency: int = 16,
) -> list[str]:
    sem = asyncio.Semaphore(concurrency)

    async def _one(prompt: str, img_url: str) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0 if temperature == 0.0 else 0.95,
            "stop": ["<|endoftext|>", "<|im_end|>"],
        }
        async with sem:
            for attempt in range(3):
                try:
                    resp = await client.post(url, json=payload, timeout=120.0)
                    resp.raise_for_status()
                    data = resp.json()
                    return str(data["choices"][0]["message"].get("content") or "")
                except Exception as exc:
                    if attempt == 2:
                        print(f"[WARN] mm gen failed after 3 tries: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                        return ""
                    await asyncio.sleep(0.5 * (attempt + 1))
        return ""

    return await asyncio.gather(*(_one(p, u) for p, u in items))


def _verify_code_rows(pool: SandboxPool, rows_and_codes: list[tuple[dict[str, Any], str, bool]], timeout_s: float = 2.5) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for row, code, ast_ok in rows_and_codes:
        tests = (row.get("meta") or {}).get("tests") or []
        if not code or not ast_ok:
            results.append({"passed": False, "status": "syntax_error", "ast_sig": None, "code": code, "passed_n": 0, "total_n": len(tests)})
            continue
        viol = check_ast_compliance(code)
        if viol:
            results.append({"passed": False, "status": "rejected", "error": viol[:120], "ast_sig": None, "code": code, "passed_n": 0, "total_n": len(tests)})
            continue
        res = pool.verify_code(code, tests, timeout_s=timeout_s)
        passed_n = int(res.get("passed", 0))
        total_n = int(res.get("total", len(tests)))
        ok = res.get("status") == "done" and total_n > 0 and passed_n == total_n
        results.append({
            "passed": ok,
            "status": str(res.get("status")),
            "error_type": res.get("error_type"),
            "ast_sig": _norm_ast_hash(code),
            "code": code,
            "passed_n": passed_n,
            "total_n": total_n,
        })
    return results


def _verify_calc_rows(pool: SandboxPool, rows_and_codes: list[tuple[dict[str, Any], str]], timeout_s: float = 2.0) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for row, raw_code in rows_and_codes:
        code = pp.strip_markdown_fences(raw_code or "").strip()
        code = re.sub(r"^答案[：:][ \t]*\r?\n?", "", code).strip()
        gold = (row.get("meta") or {}).get("value")
        if not code:
            results.append({"passed": False, "status": "empty", "code": "", "pred": None, "ast_sig": None})
            continue
        viol = check_ast_compliance(code)
        if viol:
            results.append({"passed": False, "status": "rejected", "error": viol[:120], "code": code, "pred": None, "ast_sig": None})
            continue
        res = pool.eval_math_calc(code, timeout_s=timeout_s)
        if res.get("status") == "done":
            pred = res.get("result")
            ok = _numeric_equal(pred, gold)
            results.append({
                "passed": ok,
                "status": "done",
                "code": code,
                "pred": pred,
                "gold": gold,
                "ast_sig": _norm_ast_hash(code),
            })
        else:
            results.append({
                "passed": False,
                "status": str(res.get("status")),
                "error": str(res.get("error", ""))[:120],
                "code": code,
                "pred": None,
                "gold": gold,
                "ast_sig": _norm_ast_hash(code),
            })
    return results


def load_clean_code_rows(dataset_dir: Path, hashes: dict[str, set[str]]) -> tuple[list[dict[str, Any]], int]:
    rows = load_jsonl(dataset_dir / "code.jsonl")
    clean = []
    dropped = 0
    for r in rows:
        if r.get("prefix") != "[CODE]":
            continue
        if not (r.get("meta") or {}).get("tests"):
            continue
        if is_leaked(r, "code", hashes):
            dropped += 1
            continue
        clean.append(r)
    return clean, dropped


def load_clean_calc_rows(dataset_dir: Path, hashes: dict[str, set[str]], limit: int = 1000) -> tuple[list[dict[str, Any]], int]:
    rows = load_jsonl(dataset_dir / "math.jsonl")
    clean = []
    dropped = 0
    for r in rows:
        if r.get("prefix") != "[CALC]":
            continue
        if (r.get("meta") or {}).get("value") is None:
            continue
        img_rel = r.get("image") or ""
        if not img_rel or not (dataset_dir / img_rel).exists():
            continue
        if is_leaked(r, "math", hashes):
            dropped += 1
            continue
        clean.append(r)
    rng = random.Random(SEED)
    rng.shuffle(clean)
    return clean[:limit], dropped


async def run_phase_v25(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    dataset_dir = Path(args.dataset_dir)
    banks_dir = Path(args.banks_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("[V2.5] Loading benchmark bank leakage hashes...", flush=True)
    hashes = load_benchmark_leakage_hashes(banks_dir)
    clean_code, code_dropped = load_clean_code_rows(dataset_dir, hashes)
    print(f"[V2.5] Clean [CODE] rows: {len(clean_code)} (dropped_leakage={code_dropped})", flush=True)

    comp_url = f"{args.api_base.rstrip('/')}/v1/completions"
    chat_url = f"{args.api_base.rstrip('/')}/v1/chat/completions"

    greedy_ckpt = ckpt_dir / "v25_code_greedy.jsonl"
    existing_greedy = {r["id"]: r for r in load_jsonl(greedy_ckpt)}
    todo_code = [r for r in clean_code if r["id"] not in existing_greedy]

    pool = SandboxPool(max_workers=args.sandbox_workers)
    try:
        async with httpx.AsyncClient() as client:
            # 1. Greedy T=0.0 on all clean [CODE] rows.
            if todo_code:
                print(f"[V2.5] Running Greedy T=0.0 on {len(todo_code)} [CODE] rows (BS={args.concurrency})...", flush=True)
                bs = args.batch_size
                for start in range(0, len(todo_code), bs):
                    chunk = todo_code[start : start + bs]
                    prompts = [r["prompt"] for r in chunk]
                    outs = await _gen_text_batch(
                        client, comp_url, args.model_name, prompts,
                        temperature=0.0, max_tokens=512, concurrency=args.concurrency,
                    )
                    pairs = []
                    for r, raw in zip(chunk, outs):
                        code, ast_ok = _extract_code_clean(raw, r["prompt"])
                        pairs.append((r, code, ast_ok))
                    v_res = _verify_code_rows(pool, pairs, timeout_s=2.5)
                    records = []
                    for r, vr in zip(chunk, v_res):
                        rec = {"id": r["id"], **vr}
                        records.append(rec)
                        existing_greedy[r["id"]] = rec
                    append_jsonl(greedy_ckpt, records)
                    done_n = min(start + bs, len(todo_code))
                    pass_n = sum(1 for v in existing_greedy.values() if v["passed"])
                    print(f"  [V2.5 Greedy] {done_n}/{len(todo_code)} | cumulative pass={pass_n}/{len(existing_greedy)} ({100*pass_n/max(1,len(existing_greedy)):.1f}%)", flush=True)
            else:
                print(f"[V2.5] Greedy checkpoint complete ({len(existing_greedy)} rows).", flush=True)

            # 2. High-T K=4 on V2.5-failed [CODE] rows.
            hight_ckpt = ckpt_dir / "v25_code_hight.jsonl"
            existing_hight = load_jsonl(hight_ckpt)
            done_hight_ids = {(r["id"], r["temp"]) for r in existing_hight}
            failed_rows = [r for r in clean_code if not existing_greedy.get(r["id"], {}).get("passed")]
            print(f"[V2.5] Failed [CODE] tasks for K={len(HIGHT_TEMPS)} high-T self-RFT: {len(failed_rows)}", flush=True)

            for temp in HIGHT_TEMPS:
                todo_ht = [r for r in failed_rows if (r["id"], temp) not in done_hight_ids]
                if not todo_ht:
                    continue
                print(f"[V2.5] High-T={temp} on {len(todo_ht)} failed rows...", flush=True)
                bs = args.batch_size
                rescues = 0
                for start in range(0, len(todo_ht), bs):
                    chunk = todo_ht[start : start + bs]
                    outs = await _gen_text_batch(
                        client, comp_url, args.model_name, [r["prompt"] for r in chunk],
                        temperature=temp, max_tokens=512, concurrency=args.concurrency,
                    )
                    pairs = [
                        (r, *_extract_code_clean(raw, r["prompt"]))
                        for r, raw in zip(chunk, outs)
                    ]
                    v_res = _verify_code_rows(pool, pairs, timeout_s=2.5)
                    records = []
                    for r, vr in zip(chunk, v_res):
                        if vr["passed"]:
                            rescues += 1
                        records.append({"id": r["id"], "temp": temp, **vr})
                    append_jsonl(hight_ckpt, records)
                print(f"  [V2.5 High-T={temp}] done={len(todo_ht)}, passed={rescues}", flush=True)

            # 3. Multimodal [CALC] mining on up to 1,000 clean rows.
            calc_rows, calc_dropped = load_clean_calc_rows(dataset_dir, hashes, limit=args.calc_limit)
            print(f"[V2.5] Clean [CALC] rows selected: {len(calc_rows)} (dropped_leakage={calc_dropped})", flush=True)
            calc_ckpt = ckpt_dir / "v25_math_calc.jsonl"
            existing_calc = {(r["id"], r["temp"]) for r in load_jsonl(calc_ckpt)}

            # Greedy T=0.0
            todo_calc_g = [r for r in calc_rows if (r["id"], 0.0) not in existing_calc]
            calc_greedy_ok: set[str] = {
                r["id"] for r in load_jsonl(calc_ckpt) if r.get("temp") == 0.0 and r.get("passed")
            }
            if todo_calc_g:
                print(f"[V2.5] Running [CALC] Greedy T=0.0 on {len(todo_calc_g)} rows...", flush=True)
                bs = args.batch_size
                for start in range(0, len(todo_calc_g), bs):
                    chunk = todo_calc_g[start : start + bs]
                    items = []
                    valid_chunk = []
                    for r in chunk:
                        q = _extract_calc_question(r["prompt"])
                        p = pp.build_math_calc_prompt(q)
                        img_url = _load_image_data_url(dataset_dir, r["image"])
                        if img_url:
                            items.append((p, img_url))
                            valid_chunk.append((r, p))
                    if not items:
                        continue
                    outs = await _gen_mm_batch(
                        client, chat_url, args.model_name, items,
                        temperature=0.0, max_tokens=384, concurrency=min(args.concurrency, 12),
                    )
                    v_res = _verify_calc_rows(pool, [(r, raw) for (r, _), raw in zip(valid_chunk, outs)], timeout_s=2.0)
                    records = []
                    for (r, p), vr in zip(valid_chunk, v_res):
                        if vr["passed"]:
                            calc_greedy_ok.add(r["id"])
                        records.append({"id": r["id"], "temp": 0.0, "calc_prompt": p, "image": r["image"], **vr})
                    append_jsonl(calc_ckpt, records)
                print(f"  [V2.5 CALC Greedy] pass={len(calc_greedy_ok)}/{len(calc_rows)}", flush=True)

            # High-T=0.55 on failed [CALC] rows
            todo_calc_ht = [
                r for r in calc_rows
                if r["id"] not in calc_greedy_ok and (r["id"], 0.55) not in existing_calc
            ]
            if todo_calc_ht:
                print(f"[V2.5] Running [CALC] T=0.55 on {len(todo_calc_ht)} greedy-failed rows...", flush=True)
                rescues = 0
                bs = args.batch_size
                for start in range(0, len(todo_calc_ht), bs):
                    chunk = todo_calc_ht[start : start + bs]
                    items = []
                    valid_chunk = []
                    for r in chunk:
                        q = _extract_calc_question(r["prompt"])
                        p = pp.build_math_calc_prompt(q)
                        img_url = _load_image_data_url(dataset_dir, r["image"])
                        if img_url:
                            items.append((p, img_url))
                            valid_chunk.append((r, p))
                    if not items:
                        continue
                    outs = await _gen_mm_batch(
                        client, chat_url, args.model_name, items,
                        temperature=0.55, max_tokens=384, concurrency=min(args.concurrency, 12),
                    )
                    v_res = _verify_calc_rows(pool, [(r, raw) for (r, _), raw in zip(valid_chunk, outs)], timeout_s=2.0)
                    records = []
                    for (r, p), vr in zip(valid_chunk, v_res):
                        if vr["passed"]:
                            rescues += 1
                        records.append({"id": r["id"], "temp": 0.55, "calc_prompt": p, "image": r["image"], **vr})
                    append_jsonl(calc_ckpt, records)
                print(f"  [V2.5 CALC T=0.55] rescues={rescues}/{len(todo_calc_ht)}", flush=True)
    finally:
        pool.close()

    elapsed = round(time.monotonic() - t0, 2)
    meta_path = ckpt_dir / "v25_phase_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "phase": "v25",
                "elapsed_s": elapsed,
                "clean_code_count": len(clean_code),
                "code_dropped_leakage": code_dropped,
                "calc_selected_count": len(calc_rows),
                "calc_dropped_leakage": calc_dropped,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[V2.5] Phase complete in {elapsed}s.", flush=True)


async def run_phase_base(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    dataset_dir = Path(args.dataset_dir)
    banks_dir = Path(args.banks_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    hashes = load_benchmark_leakage_hashes(banks_dir)
    clean_code, _ = load_clean_code_rows(dataset_dir, hashes)
    v25_greedy = {r["id"]: r for r in load_jsonl(ckpt_dir / "v25_code_greedy.jsonl")}

    failed_rows = [r for r in clean_code if not v25_greedy.get(r["id"], {}).get("passed")]
    passed_rows = [r for r in clean_code if v25_greedy.get(r["id"], {}).get("passed")]
    rng = random.Random(SEED)
    rng.shuffle(passed_rows)
    selected_passed = passed_rows[: args.base_passed_limit]
    target_rows = failed_rows + selected_passed
    print(
        f"[BASE] Target rows: {len(target_rows)} "
        f"(v25_failed={len(failed_rows)}, v25_passed_sample={len(selected_passed)})",
        flush=True,
    )

    comp_url = f"{args.api_base.rstrip('/')}/v1/completions"
    base_ckpt = ckpt_dir / "base_code.jsonl"
    existing_base = {(r["id"], r["temp"]) for r in load_jsonl(base_ckpt)}

    pool = SandboxPool(max_workers=args.sandbox_workers)
    try:
        async with httpx.AsyncClient() as client:
            for temp in (0.0, 0.5):
                todo = [r for r in target_rows if (r["id"], temp) not in existing_base]
                if not todo:
                    print(f"[BASE] Temp={temp} already complete.", flush=True)
                    continue
                print(f"[BASE] Running T={temp} on {len(todo)} [CODE] rows...", flush=True)
                bs = args.batch_size
                pass_cnt = 0
                for start in range(0, len(todo), bs):
                    chunk = todo[start : start + bs]
                    outs = await _gen_text_batch(
                        client, comp_url, args.model_name, [r["prompt"] for r in chunk],
                        temperature=temp, max_tokens=512, concurrency=args.concurrency,
                    )
                    pairs = [
                        (r, *_extract_code_clean(raw, r["prompt"]))
                        for r, raw in zip(chunk, outs)
                    ]
                    v_res = _verify_code_rows(pool, pairs, timeout_s=2.5)
                    records = []
                    for r, vr in zip(chunk, v_res):
                        if vr["passed"]:
                            pass_cnt += 1
                        records.append({"id": r["id"], "temp": temp, **vr})
                    append_jsonl(base_ckpt, records)
                    done_n = min(start + bs, len(todo))
                    print(f"  [BASE T={temp}] {done_n}/{len(todo)} | batch_cum_pass={pass_cnt}/{done_n}", flush=True)
    finally:
        pool.close()

    elapsed = round(time.monotonic() - t0, 2)
    (ckpt_dir / "base_phase_meta.json").write_text(
        json.dumps(
            {
                "phase": "base",
                "elapsed_s": elapsed,
                "base_model_path": args.base_model_path,
                "target_rows": len(target_rows),
                "v25_failed": len(failed_rows),
                "v25_passed_sample": len(selected_passed),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[BASE] Phase complete in {elapsed}s.", flush=True)


def run_phase_harvest(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    dataset_dir = Path(args.dataset_dir)
    banks_dir = Path(args.banks_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpt"

    hashes = load_benchmark_leakage_hashes(banks_dir)
    clean_code, code_dropped = load_clean_code_rows(dataset_dir, hashes)
    code_by_id = {r["id"]: r for r in clean_code}

    v25_greedy = {r["id"]: r for r in load_jsonl(ckpt_dir / "v25_code_greedy.jsonl")}
    v25_hight = load_jsonl(ckpt_dir / "v25_code_hight.jsonl")
    base_rows = load_jsonl(ckpt_dir / "base_code.jsonl")
    calc_rows = load_jsonl(ckpt_dir / "v25_math_calc.jsonl")

    v25_meta = json.loads((ckpt_dir / "v25_phase_meta.json").read_text()) if (ckpt_dir / "v25_phase_meta.json").exists() else {}
    base_meta = json.loads((ckpt_dir / "base_phase_meta.json").read_text()) if (ckpt_dir / "base_phase_meta.json").exists() else {}

    # 1. Harvest code_rft.jsonl
    # Deduplicate by (norm_prompt_hash, ast_sig). Prioritize base_rescue > v25_self_rescue > diverse_ast.
    seen_prompt_ast: set[tuple[str, str]] = set()
    code_rft: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()

    def _add_rft(rid: str, code: str, ast_sig: str | None, bucket: str, temp: float, source_model: str) -> None:
        src_row = code_by_id.get(rid)
        if not src_row or not code or not ast_sig:
            return
        ph = _sha256_text(src_row["prompt"])
        key = (ph, ast_sig)
        if key in seen_prompt_ast:
            return
        seen_prompt_ast.add(key)
        bucket_counts[bucket] += 1
        code_rft.append({
            "id": f"v3_rft_{len(code_rft):05d}",
            "orig_id": rid,
            "kind": "code",
            "prefix": "[CODE]",
            "image": "",
            "prompt": src_row["prompt"],
            "target": code,
            "source_bucket": bucket,
            "source_model": source_model,
            "temp": temp,
            "ast_sig": ast_sig,
            "meta": {
                "source": f"v3_mine:{bucket}",
                "tests": (src_row.get("meta") or {}).get("tests", []),
            },
        })

    # Bucket 1: base_rescue (Base PASS & V2.5 Greedy FAIL)
    for r in sorted(base_rows, key=lambda x: x.get("temp", 0.0)):
        if r.get("passed") and not v25_greedy.get(r["id"], {}).get("passed"):
            _add_rft(r["id"], r.get("code", ""), r.get("ast_sig"), "base_rescue", float(r.get("temp", 0.0)), "base")

    # Bucket 2: v25_self_rescue (V2.5 high-T PASS & V2.5 Greedy FAIL)
    for r in sorted(v25_hight, key=lambda x: x.get("temp", 0.0)):
        if r.get("passed") and not v25_greedy.get(r["id"], {}).get("passed"):
            _add_rft(r["id"], r.get("code", ""), r.get("ast_sig"), "v25_self_rescue", float(r.get("temp", 0.0)), "v25")

    # Bucket 3: diverse_ast (Base or high-T V2.5 PASS with DIFFERENT normalized AST from V2.5 Greedy)
    for r in base_rows:
        g = v25_greedy.get(r["id"], {})
        if r.get("passed") and g.get("passed") and r.get("ast_sig") and r.get("ast_sig") != g.get("ast_sig"):
            _add_rft(r["id"], r.get("code", ""), r.get("ast_sig"), "diverse_ast", float(r.get("temp", 0.0)), "base")
    for r in v25_hight:
        g = v25_greedy.get(r["id"], {})
        if r.get("passed") and g.get("passed") and r.get("ast_sig") and r.get("ast_sig") != g.get("ast_sig"):
            _add_rft(r["id"], r.get("code", ""), r.get("ast_sig"), "diverse_ast", float(r.get("temp", 0.0)), "v25")

    write_jsonl(out_dir / "code_rft.jsonl", code_rft)

    # 2. Harvest code_test.jsonl (target 400 sandbox-verified [TEST] rows from reference target + ground-truth asserts)
    rng = random.Random(SEED)
    test_candidates = list(clean_code)
    rng.shuffle(test_candidates)
    code_test: list[dict[str, Any]] = []
    pool = SandboxPool(max_workers=args.sandbox_workers)
    try:
        for row in test_candidates:
            if len(code_test) >= 400:
                break
            ref_code = str(row.get("target") or "").strip()
            gt_tests = (row.get("meta") or {}).get("tests") or []
            if not ref_code or len(gt_tests) < 3:
                continue
            sig_info = extract_func_signature(row["prompt"])
            if not sig_info:
                continue
            func_name, arity = sig_info
            kept, _ = filter_generated_asserts(
                gt_tests, func_name, arity, tier="gold", source="gt"
            )
            if len(kept) < 3:
                continue
            # Prefer edge-case mode on ~50% of harvested rows when >=3 edge asserts exist.
            edge_lines = [k.line for k in kept if _is_edge_assert(k.line)]
            normal_lines = [k.line for k in kept if not _is_edge_assert(k.line)]
            use_edge = (len(code_test) % 2 == 1) and len(edge_lines) >= 2
            if use_edge:
                chosen = (edge_lines + normal_lines)[:3]
                mode = "edge"
            else:
                chosen = (normal_lines + edge_lines)[:3]
                mode = "normal"
            if len(chosen) < 3:
                continue
            res = pool.verify_code(ref_code, chosen, timeout_s=2.0)
            if res.get("status") == "done" and int(res.get("passed", 0)) == len(chosen):
                code_test.append({
                    "id": f"v3_test_{len(code_test):05d}",
                    "orig_id": row["id"],
                    "kind": "code",
                    "prefix": "[TEST]",
                    "image": "",
                    "prompt": _build_codet_prompt(row["prompt"], func_name, mode),
                    "target": "\n".join(chosen),
                    "meta": {"source": f"v3_gt_assert:{mode}", "func_name": func_name, "verified": True},
                })
    finally:
        pool.close()
    write_jsonl(out_dir / "code_test.jsonl", code_test)

    # 3. Harvest math_calc.jsonl (up to 500 verified [CALC] rows, prioritizing greedy-failed rescues & distinct ASTs)
    calc_greedy_pass_ids = {r["id"] for r in calc_rows if r.get("temp") == 0.0 and r.get("passed")}
    calc_seen: set[tuple[str, str]] = set()
    math_calc: list[dict[str, Any]] = []

    def _add_calc(r: dict[str, Any], bucket: str) -> None:
        if len(math_calc) >= 500:
            return
        if not r.get("passed") or not r.get("code") or not r.get("ast_sig"):
            return
        key = (r["id"], r["ast_sig"])
        if key in calc_seen:
            return
        calc_seen.add(key)
        math_calc.append({
            "id": f"v3_calc_{len(math_calc):05d}",
            "orig_id": r["id"],
            "kind": "math",
            "prefix": "[CALC]",
            "image": r.get("image", ""),
            "prompt": r["calc_prompt"],
            "target": r["code"],
            "source_bucket": bucket,
            "temp": r.get("temp", 0.0),
            "ast_sig": r["ast_sig"],
            "meta": {"source": f"v3_calc:{bucket}", "value": r.get("gold"), "verified": True},
        })

    # Priority 1: greedy-failed rescues (T=0.55 pass)
    for r in calc_rows:
        if r.get("temp", 0.0) > 0.0 and r.get("passed") and r["id"] not in calc_greedy_pass_ids:
            _add_calc(r, "calc_self_rescue")
    # Priority 2: greedy passes
    for r in calc_rows:
        if r.get("temp", 0.0) == 0.0 and r.get("passed"):
            _add_calc(r, "calc_greedy_verified")
    write_jsonl(out_dir / "math_calc.jsonl", math_calc)

    # 4. poem_protect.jsonl (400 clean anti-forgetting Poem rows)
    raw_poem = load_jsonl(dataset_dir / "poem.jsonl")
    clean_poem = []
    poem_dropped = 0
    for r in raw_poem:
        if is_leaked(r, "poem", hashes):
            poem_dropped += 1
            continue
        clean_poem.append(r)
    rng.shuffle(clean_poem)
    poem_protect = clean_poem[:400]
    write_jsonl(out_dir / "poem_protect.jsonl", poem_protect)

    # 5. arc_prog.jsonl (200 clean verified ARC [PROGRAM] rows)
    raw_arc = load_jsonl(dataset_dir / "arc.jsonl")
    clean_arc_prog = []
    arc_dropped = 0
    for r in raw_arc:
        if is_leaked(r, "arc", hashes):
            arc_dropped += 1
            continue
        if r.get("prefix") == "[PROGRAM]":
            clean_arc_prog.append(r)
    rng.shuffle(clean_arc_prog)
    arc_prog = clean_arc_prog[:200]
    write_jsonl(out_dir / "arc_prog.jsonl", arc_prog)

    # 6. Audit JSON
    v25_total = len(v25_greedy)
    v25_pass = sum(1 for r in v25_greedy.values() if r.get("passed"))
    base_g = [r for r in base_rows if r.get("temp") == 0.0]
    base_g_pass = sum(1 for r in base_g if r.get("passed"))
    base_g_on_v25_fail = [r for r in base_g if not v25_greedy.get(r["id"], {}).get("passed")]
    base_g_rescue_pass = sum(1 for r in base_g_on_v25_fail if r.get("passed"))

    calc_g = [r for r in calc_rows if r.get("temp") == 0.0]
    calc_g_pass = sum(1 for r in calc_g if r.get("passed"))
    calc_rescues = sum(1 for r in math_calc if r.get("source_bucket") == "calc_self_rescue")

    audit = {
        "task": "W9-H1a V3 Code/Test/Math GPU4 Miner",
        "base_model_path": args.base_model_path,
        "v25_model_path": DEFAULT_V25_MODEL,
        "dataset_dir": str(dataset_dir),
        "out_dir": str(out_dir),
        "dropped_leakage": {
            "code": code_dropped,
            "math_calc_sample": v25_meta.get("calc_dropped_leakage", 0),
            "poem": poem_dropped,
            "arc": arc_dropped,
        },
        "v25_greedy_total": v25_total,
        "v25_greedy_pass": v25_pass,
        "v25_greedy_pass_rate": round(v25_pass / max(1, v25_total), 4),
        "base_greedy_total": len(base_g),
        "base_greedy_pass": base_g_pass,
        "base_greedy_pass_rate": round(base_g_pass / max(1, len(base_g)), 4),
        "base_greedy_on_v25_fail_total": len(base_g_on_v25_fail),
        "base_greedy_on_v25_fail_pass": base_g_rescue_pass,
        "base_rescue_count": int(bucket_counts["base_rescue"]),
        "v25_self_rescue_count": int(bucket_counts["v25_self_rescue"]),
        "diverse_ast_count": int(bucket_counts["diverse_ast"]),
        "code_rft_total": len(code_rft),
        "code_test_count": len(code_test),
        "math_calc_greedy_total": len(calc_g),
        "math_calc_greedy_pass": calc_g_pass,
        "math_calc_greedy_pass_rate": round(calc_g_pass / max(1, len(calc_g)), 4),
        "math_calc_self_rescue_count": calc_rescues,
        "math_calc_count": len(math_calc),
        "poem_protect_count": len(poem_protect),
        "arc_prog_count": len(arc_prog),
        "elapsed_s": {
            "v25_phase": v25_meta.get("elapsed_s"),
            "base_phase": base_meta.get("elapsed_s"),
            "harvest_phase": round(time.monotonic() - t0, 2),
        },
    }
    audit_path = out_dir / "w9h1a_mining_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="W9-H1a V3 Code/Test/Math GPU4 Miner")
    ap.add_argument("--phase", choices=["v25", "base", "harvest"], required=True)
    ap.add_argument("--api-base", default="http://127.0.0.1:18084")
    ap.add_argument("--model-name", default="team-model")
    ap.add_argument("--base-model-path", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    ap.add_argument("--banks-dir", default=DEFAULT_BANKS_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--sandbox-workers", type=int, default=8)
    ap.add_argument("--calc-limit", type=int, default=1000)
    ap.add_argument("--base-passed-limit", type=int, default=1000)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.phase == "v25":
        asyncio.run(run_phase_v25(args))
    elif args.phase == "base":
        asyncio.run(run_phase_base(args))
    else:
        run_phase_harvest(args)


if __name__ == "__main__":
    main()
