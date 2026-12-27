#!/usr/bin/env python3
"""Official local grading for qwen4-35b-a3b Dev-28 Vision-3 (+ cast_full) & full 7-task merge."""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"d:\Workspace\lmfs\lmfs-champ")
BANKS = Path(r"d:\Workspace\lmfs\final-bench\full\benchmark\banks")
MANIFEST = ROOT / "contracts" / "split_manifest.json"
PROBE_DIR = ROOT / "reports" / "qwen4_35b_probe"
VISION_PREDS = PROBE_DIR / "qwen4_35b_dev28_vision_preds.jsonl"
TEXT_SUMMARY = PROBE_DIR / "qwen4_35b_dev28_summary.json"
VISION_DETAILS = PROBE_DIR / "qwen4_35b_dev28_vision_graded_details.jsonl"
FULL7_SUMMARY = PROBE_DIR / "qwen4_35b_dev28_full7_summary.json"

sys.path.insert(0, str(ROOT))
from contracts import prompt_protocol as pp
from eval.eval_dev import grade as official_grade

WEIGHTS_7 = {
    "arc": 20,
    "poem": 20,
    "riddle": 20,
    "code": 30,
    "math": 20,
    "picture": 20,
    "cast": 30,
}


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return round(s[math.ceil(p * len(s)) - 1], 2)


def strip_think_strict(text: str) -> str:
    s = (text or "").strip()
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1].strip()
    if "<think>" in s:
        return ""
    return s


def strip_markdown_and_prefix(s: str) -> str:
    s = s.strip()
    # Unwrap fenced code block if present
    blocks = re.findall(r"```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)```", s, flags=re.S)
    if blocks:
        s = blocks[-1].strip()
    # Take first non-empty line if multi-line after stripping bold/quotes
    s = s.replace("**", "").replace("__", "").strip()
    s = re.sub(r"^(?:答案|角色|结果|成语|人物|回答|最终答案)\s*[：:]\s*", "", s).strip()
    s = s.strip("`").strip()
    return s


def extract_math_number(s: str) -> str:
    # Check \boxed{...} first
    boxed = re.findall(r"\\boxed\{([^}]+)\}", s)
    if boxed:
        cand = boxed[-1].replace(",", "").replace("−", "-").strip()
        m = re.search(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", cand)
        if m:
            return m.group(0)
    cleaned = strip_markdown_and_prefix(s).replace(",", "").replace("−", "-")
    # Exact numeric string
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", cleaned):
        return cleaned
    # Remove trailing units / punctuation like °, %, 度, 个, 元, 。
    cleaned_first = cleaned.splitlines()[0].strip() if cleaned else ""
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:°|度|%|cm|m|km|个|元|人|只|天|小时|分钟|秒|平方.*|立方.*)?[.。!！]?", cleaned_first):
        m = re.match(r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))", cleaned_first)
        if m:
            return m.group(1)
    # Fallback: last numeric token in text
    nums = re.findall(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", cleaned)
    return nums[-1] if nums else cleaned


def extract_cast_candidate(s: str, card_prompt: str) -> str:
    cleaned = strip_markdown_and_prefix(s)
    if not cleaned:
        return ""
    candidates = pp.parse_cast_candidates(card_prompt)
    first_line = cleaned.splitlines()[0].strip().rstrip("。.!！,，")
    # Exact candidate match
    if first_line in candidates:
        return first_line
    # Letter A-I mapping (if prompt lists A./B./...)
    letter_m = re.fullmatch(r"(?:选项\s*)?([A-I])(?:[.)、）:：\s].*)?", first_line, flags=re.I)
    if letter_m:
        idx = ord(letter_m.group(1).upper()) - ord("A")
        if 0 <= idx < len(candidates):
            return candidates[idx]
    # Single unambiguous candidate substring match (check first line first, then full text)
    for text_to_scan in (first_line, cleaned):
        hits = [c for c in candidates if c and c in text_to_scan]
        if len(hits) == 1:
            return hits[0]
    return first_line


def extract_clean(kind: str, raw_content: str, card_prompt: str) -> str:
    s = strip_think_strict(raw_content)
    if not s:
        return ""
    if kind == "math":
        return extract_math_number(s)
    if kind in ("cast", "cast_full"):
        return extract_cast_candidate(s, card_prompt)
    if kind == "picture":
        cleaned = strip_markdown_and_prefix(s)
        first_line = cleaned.splitlines()[0].strip() if cleaned else ""
        # Strip trailing punctuation / parenthetical explanation
        first_line = re.sub(r"[。.!！]+$", "", first_line).strip()
        first_line = re.sub(r"\s*[（(].*$", "", first_line).strip()
        return first_line
    return strip_markdown_and_prefix(s)


def load_dev_cards() -> tuple[dict[str, dict], set[str], set[str]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dev_banks = set(manifest["splits"]["dev"])
    calib_banks = set(manifest["splits"]["calib"])
    holdout_banks = set(manifest["splits"]["locked_holdout"])
    assert len(dev_banks) == 28
    assert not (dev_banks & (calib_banks | holdout_banks))

    cards: dict[str, dict] = {}
    for bank in sorted(dev_banks):
        arr = json.loads((BANKS / bank / "cards.json").read_text(encoding="utf-8"))
        for pos, c in enumerate(arr, 1):
            cards[f"bank-{bank}-{pos:02d}"] = c
    return cards, calib_banks, holdout_banks


def main() -> None:
    cards, calib_banks, holdout_banks = load_dev_cards()

    # Load predictions, keeping last clean entry per id if duplicates
    by_id: dict[str, dict] = {}
    total_lines = 0
    for line in VISION_PREDS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        total_lines += 1
        rec = json.loads(line)
        rid = rec["id"]
        if rid not in by_id or not rec.get("error"):
            by_id[rid] = rec

    # Compliance check
    calib_hits = 0
    holdout_hits = 0
    for rid in by_id:
        base_id = rid.split("#", 1)[0]
        m = re.fullmatch(r"bank-(\d{2})-\d{2}", base_id)
        assert m, f"Unexpected ID format: {rid}"
        b = m.group(1)
        if b in calib_banks:
            calib_hits += 1
        if b in holdout_banks:
            holdout_hits += 1

    assert calib_hits == 0 and holdout_hits == 0, f"Leak! calib={calib_hits} holdout={holdout_hits}"
    kind_counts = Counter(r["kind"] for r in by_id.values())
    assert len(by_id) == 224, f"Expected 224 unique IDs, got {len(by_id)} (lines={total_lines}, counts={dict(kind_counts)})"
    for k in ("math", "picture", "cast", "cast_full"):
        assert kind_counts[k] == 56, f"Expected 56 for {k}, got {kind_counts[k]}"

    # Grade all 224
    graded_rows: list[dict] = []
    by_kind_stats: dict[str, dict] = {}

    for kind in ("math", "picture", "cast", "cast_full"):
        recs = sorted([r for r in by_id.values() if r["kind"] == kind], key=lambda x: x["id"])
        strict_ok = 0
        clean_ok = 0
        strict_rev = 0
        clean_rev = 0
        trunc = 0
        errs = 0
        empty = 0
        lats = []
        ctoks = []
        rtoks = []
        ptoks = []
        sample_failures = []

        for r in recs:
            rid = r["id"]
            base_id = rid.split("#", 1)[0]
            card = cards[base_id]
            raw_content = r.get("content") or ""
            strict_ans = strip_think_strict(raw_content)
            clean_ans = extract_clean(kind, raw_content, card["prompt"])

            sg, sr = official_grade(card, strict_ans, None)
            cg, cr = official_grade(card, clean_ans, None)

            if sg == "correct":
                strict_ok += 1
            elif sg == "review":
                strict_rev += 1
            if cg == "correct":
                clean_ok += 1
            elif cg == "review":
                clean_rev += 1

            if r.get("finish_reason") == "length":
                trunc += 1
            if r.get("error"):
                errs += 1
            if not strict_ans:
                empty += 1

            if r.get("latency_ms") is not None:
                lats.append(float(r["latency_ms"]))
            if r.get("completion_tokens") is not None:
                ctoks.append(int(r["completion_tokens"]))
            if r.get("reasoning_tokens") is not None:
                rtoks.append(int(r["reasoning_tokens"]))
            if r.get("prompt_tokens") is not None:
                ptoks.append(int(r["prompt_tokens"]))

            if cg != "correct" and len(sample_failures) < 6:
                sample_failures.append({
                    "id": rid,
                    "clean_grade": cg,
                    "clean_reason": cr,
                    "clean_ans": clean_ans[:80],
                    "strict_ans": strict_ans[:80],
                    "ref": card["reference"].splitlines()[0][:80],
                    "finish_reason": r.get("finish_reason"),
                    "tokens": r.get("completion_tokens"),
                })

            graded_rows.append({
                "id": rid,
                "base_id": base_id,
                "kind": kind,
                "strict_ans": strict_ans,
                "clean_ans": clean_ans,
                "strict_grade": sg,
                "strict_reason": sr,
                "clean_grade": cg,
                "clean_reason": cr,
                "latency_ms": r.get("latency_ms"),
                "prompt_tokens": r.get("prompt_tokens"),
                "completion_tokens": r.get("completion_tokens"),
                "reasoning_tokens": r.get("reasoning_tokens"),
                "finish_reason": r.get("finish_reason"),
                "error": r.get("error"),
            })

        w = WEIGHTS_7.get(kind, 30)
        by_kind_stats[kind] = {
            "count": len(recs),
            "strict_correct": strict_ok,
            "strict_acc": round(strict_ok / len(recs), 4),
            "clean_correct": clean_ok,
            "clean_acc": round(clean_ok / len(recs), 4),
            "strict_review": strict_rev,
            "clean_review": clean_rev,
            "strict_points": round(strict_ok / len(recs) * w, 4),
            "clean_points": round(clean_ok / len(recs) * w, 4),
            "points_max": w,
            "p50_ms": percentile(lats, 0.50),
            "p95_ms": percentile(lats, 0.95),
            "avg_ms": round(statistics.mean(lats), 2) if lats else 0.0,
            "avg_prompt_tokens": round(statistics.mean(ptoks), 2) if ptoks else 0.0,
            "avg_completion_tokens": round(statistics.mean(ctoks), 2) if ctoks else 0.0,
            "avg_reasoning_tokens": round(statistics.mean(rtoks), 2) if rtoks else 0.0,
            "length_truncated": trunc,
            "errors": errs,
            "empty_content": empty,
            "sample_failures": sample_failures,
        }

    # Write graded details
    with VISION_DETAILS.open("w", encoding="utf-8") as fout:
        for row in graded_rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Merge with Text-4 summary
    text_sum = json.loads(TEXT_SUMMARY.read_text(encoding="utf-8"))
    all7_kinds = {}
    for k in ("arc", "poem", "riddle", "code"):
        all7_kinds[k] = text_sum["by_kind"][k]
    for k in ("math", "picture", "cast"):
        all7_kinds[k] = by_kind_stats[k]

    strict_total_160 = round(sum(all7_kinds[k]["strict_points"] for k in WEIGHTS_7), 4)
    clean_total_160 = round(sum(all7_kinds[k]["clean_points"] for k in WEIGHTS_7), 4)

    # Reference baselines
    v3_s080 = {
        "arc": 14, "poem": 44, "riddle": 26, "code": 45,
        "math": 28, "picture": 24, "cast": 22,
    }
    v3_s080_stacked = {
        "arc": 17, "poem": 44, "riddle": 26, "code": 49,
        "math": 28, "picture": 24, "cast": 22,
    }

    delta_vs_v3 = {}
    for k in ("arc", "poem", "riddle", "code", "math", "picture", "cast"):
        c_35b = all7_kinds[k]["clean_correct"]
        c_v3 = v3_s080[k]
        c_stk = v3_s080_stacked[k]
        w = WEIGHTS_7[k]
        delta_vs_v3[k] = {
            "weight": w,
            "qwen4_35b_strict": all7_kinds[k]["strict_correct"],
            "qwen4_35b_clean": c_35b,
            "v3_s080": c_v3,
            "v3_s080_stacked": c_stk,
            "delta_cards_vs_v3": c_35b - c_v3,
            "delta_pts_vs_v3": round((c_35b - c_v3) / 56.0 * w, 4),
            "delta_cards_vs_stacked": c_35b - c_stk,
            "delta_pts_vs_stacked": round((c_35b - c_stk) / 56.0 * w, 4),
        }

    # Check if any per-card V3 details exist for math/picture/cast
    v3_per_card_note = {
        "math": "No local per-card JSONL in reports/w9_v3_eval/ (only eval_v3_s080_summary.json total: 28/56).",
        "picture": "No local per-card JSONL in reports/w9_v3_eval/ (only eval_v3_s080_summary.json total: 24/56, review=32).",
        "cast": "No local per-card JSONL in reports/w9_v3_eval/ (only eval_v3_s080_summary.json total: 22/56; cast_full control: 33/56).",
    }

    full7 = {
        "model": "qwen4-35b-a3b (Q4, qengine-vision:1.7.4, --vision 1)",
        "split": "dev",
        "calib_requests": calib_hits,
        "locked_holdout_requests": holdout_hits,
        "vision_probe_total_requests": len(by_id),
        "vision_probe_concurrency": 1,
        "text_probe_total_requests": text_sum["total_cards_evaluated"],
        "text_probe_concurrency": text_sum["concurrency"],
        "points_max": 160,
        "scoreboard_160": {
            "Qwen3.5-4B-Base": 48.75,
            "W9-V3_s080": round(sum(v3_s080[k] / 56.0 * WEIGHTS_7[k] for k in WEIGHTS_7), 4),
            "W9-V3_s080_stacked_zero_help": round(sum(v3_s080_stacked[k] / 56.0 * WEIGHTS_7[k] for k in WEIGHTS_7), 4),
            "Qwen4-35B-A3B_Strict": strict_total_160,
            "Qwen4-35B-A3B_Clean": clean_total_160,
        },
        "by_kind_7": all7_kinds,
        "cast_full_control": by_kind_stats["cast_full"],
        "delta_vs_v3_s080": delta_vs_v3,
        "overlap_vs_v3_s080_text": text_sum.get("overlap_vs_v3_s080", {}),
        "overlap_vs_v3_s080_vision_note": v3_per_card_note,
    }
    FULL7_SUMMARY.write_text(json.dumps(full7, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact console report
    print("=== VISION-3 + CAST_FULL (Dev 28, n=56 each) ===")
    for k in ("math", "picture", "cast", "cast_full"):
        st = by_kind_stats[k]
        print(
            f"{k:10s} strict={st['strict_correct']:2d}/56 ({st['strict_points']:5.2f}/{st['points_max']}) "
            f"clean={st['clean_correct']:2d}/56 ({st['clean_points']:5.2f}/{st['points_max']}) "
            f"rev={st['clean_review']:2d} trunc={st['length_truncated']} err={st['errors']} "
            f"p50={st['p50_ms']:.0f}ms p95={st['p95_ms']:.0f}ms tok={st['avg_completion_tokens']:.0f} reas={st['avg_reasoning_tokens']:.0f}"
        )
    print("\n=== FULL 7-TASK SCOREBOARD (160 pts) ===")
    for name, pts in full7["scoreboard_160"].items():
        print(f"  {name:32s}: {pts:6.2f} / 160")
    print("\n=== PER-TASK DELTA vs W9-V3 s080 ===")
    for k, d in delta_vs_v3.items():
        print(
            f"  {k:8s} (w={d['weight']:2d}): 35B={d['qwen4_35b_strict']:2d}/{d['qwen4_35b_clean']:2d} "
            f"vs V3={d['v3_s080']:2d} (Δ={d['delta_cards_vs_v3']:+3d} cards, {d['delta_pts_vs_v3']:+6.2f} pts) "
            f"| stacked={d['v3_s080_stacked']:2d} (Δ={d['delta_cards_vs_stacked']:+3d}, {d['delta_pts_vs_stacked']:+6.2f} pts)"
        )
    print(f"\nSaved: {FULL7_SUMMARY}")
    print(f"Saved: {VISION_DETAILS}")


if __name__ == "__main__":
    main()
