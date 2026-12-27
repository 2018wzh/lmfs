#!/usr/bin/env python3
"""Official local grading & W9-V3 s080 headroom analysis for qwen4-35b-a3b Dev-28 text-4 probe."""
from __future__ import annotations

import ast
import json
import math
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(r"d:\Workspace\lmfs\lmfs-champ")
BANKS = Path(r"d:\Workspace\lmfs\final-bench\full\benchmark\banks")
MANIFEST = ROOT / "contracts" / "split_manifest.json"
PROBE_DIR = ROOT / "reports" / "qwen4_35b_probe"
PREDS_PATH = PROBE_DIR / "qwen4_35b_dev28_text_preds.jsonl"
SUMMARY_PATH = PROBE_DIR / "qwen4_35b_dev28_summary.json"
V3_DIR = ROOT / "reports" / "w9_v3_eval"

sys.path.insert(0, str(ROOT))
from contracts import prompt_protocol as pp
from harness.sandbox import SandboxPool

WEIGHTS = {"arc": 20, "poem": 20, "riddle": 20, "code": 30}
TARGET_KINDS = ("arc", "poem", "riddle", "code")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return round(s[math.ceil(p * len(s)) - 1], 2)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold().strip()
    return "".join(
        c for i, c in enumerate(s)
        if c in "-+−" or (c == "." and i + 1 < len(s) and s[i + 1].isdigit())
        or not (c.isspace() or unicodedata.category(c).startswith("P"))
    )


def aliases(kind: str, ref: str) -> set[str]:
    if kind == "object":
        ref = ref.split("。", 1)[0]
    if kind == "cast":
        first, _, rest = ref.partition("\n")
        ref = first.split("（", 1)[0] + "/" + rest.partition("：")[2]
    lines: list[str] = []
    for line in ref.splitlines():
        lines.extend(
            re.sub(
                r"^\s*(?:其他可接受写法|可接受答案|acceptable answers)\s*[:：]\s*",
                "",
                line,
                flags=re.I,
            ).split("/")
        )
    return {norm(x) for x in lines if norm(x)}


def strip_think_strict(text: str) -> str:
    s = (text or "").strip()
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1].strip()
    if "<think>" in s:
        return ""
    return s


def extract_clean(kind: str, raw_content: str) -> str:
    s = strip_think_strict(raw_content)
    if not s:
        return ""

    if kind == "arc":
        # Prefer fenced json/text block, then last valid 2D int matrix via JSONDecoder
        blocks = re.findall(r"```(?:json|python|text)?\s*\n(.*?)```", s, flags=re.S | re.I)
        candidates = list(reversed(blocks)) + [s]
        dec = json.JSONDecoder()
        for cand in candidates:
            # Find all '[' starts from the end? No, scan forward and take last valid 2D int grid
            last_grid = None
            idx = 0
            while True:
                pos = cand.find("[", idx)
                if pos == -1:
                    break
                try:
                    obj, end = dec.raw_decode(cand[pos:])
                    if (
                        isinstance(obj, list) and obj
                        and all(isinstance(r, list) and r and len(r) == len(obj[0]) and all(type(c) is int for c in r) for r in obj)
                    ):
                        last_grid = obj
                        idx = pos + end
                        continue
                except json.JSONDecodeError:
                    pass
                idx = pos + 1
            if last_grid is not None:
                return json.dumps(last_grid, separators=(",", ":"))
        return s.strip()

    if kind == "code":
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.S | re.I)
        if blocks:
            # Prefer the last block containing 'def '
            for b in reversed(blocks):
                if re.search(r"^\s*def\s+\w+\s*\(", b, flags=re.M):
                    return b.strip("\r\n")
            return blocks[-1].strip("\r\n")
        m = re.search(r"((?:^(?:from|import)\s+.*\n)*^def\s+\w+\s*\(.*)", s, flags=re.M | re.S)
        if m:
            return m.group(1).strip("\r\n")
        return s.strip("\r\n")

    if kind == "poem":
        s2 = re.sub(r"^\s*```(?:text|markdown)?\s*\n(.*?)```\s*$", r"\1", s, flags=re.S | re.I).strip()
        s2 = re.sub(r"^(?:答案|谜底|答|诗句|原文|完整诗句|填入后|缺失部分)[：:\s]*", "", s2).strip()
        return s2

    if kind == "riddle":
        s2 = re.sub(r"^\s*```(?:text|markdown)?\s*\n(.*?)```\s*$", r"\1", s, flags=re.S | re.I).strip()
        s2 = re.sub(r"^(?:答案|谜底|答|猜|结果)[：:\s]*", "", s2).strip()
        # If multiple lines, check first non-empty line or strip trailing punctuation
        # Check for explicit "谜底：XXX" anywhere
        m = re.findall(r"(?:谜底|答案)[：:]\s*([^\n。；;]+)", s)
        if m:
            cand = m[-1].strip()
            cand = re.sub(r"^[\"'“”‘’《》*`]+|[\"'“”‘’《》*`。；;.!！]+$", "", cand).strip()
            if cand:
                return cand
        first_line = next((ln.strip() for ln in s2.splitlines() if ln.strip()), "")
        first_line = re.sub(r"^(?:谜底|答案|答)[：:\s]*", "", first_line).strip()
        first_line = re.sub(r"^[\"'“”‘’*`]+|[\"'“”‘’*`。!！]+$", "", first_line).strip()
        return first_line

    return s


def grade_official(card: dict, answer: str, pool: SandboxPool) -> tuple[str, str]:
    kind, ref = card["kind"], card["reference"].strip()
    if not answer:
        return "wrong", "empty"
    if kind == "code":
        try:
            ast.parse(answer)
        except SyntaxError:
            return "wrong", "syntax"
        result = pool.verify_code(answer, ref)
        if result["status"] == "done" and result["total"] > 0:
            if any("PermissionError" in c["error"] or "ImportError" in c["error"] for c in result["cases"]):
                return "review", "restricted_operation"
            return ("correct" if result["passed"] == result["total"] else "wrong"), f'{result["passed"]}/{result["total"]}'
        if result["status"] == "rejected":
            return "review", "restricted_operation"
        return "review", result["status"]
    if kind == "arc":
        try:
            correct = pp.compact_to_grid(answer) == json.loads(ref)
        except (ValueError, TypeError):
            try:
                obj = json.loads(answer)
                correct = obj == json.loads(ref)
            except Exception:
                return "wrong", "matrix_format"
        return ("correct", "match") if correct else ("wrong", "mismatch")
    if kind == "poem":
        title, _, body = ref.partition("\n待填部分\n")
        gap, sep, full = body.partition("\n完整原文\n")
        if not sep:
            return "review", "poem_reference"
        if title == "《国风·卫风·木瓜》":
            gap = gap.replace("投我以木李，报之以琼九。", "投我以木李，报之以琼玖。")
            full = full.replace("投我以木李，报之以琼九。", "投我以木李，报之以琼玖。")
        verse = lambda s: "".join(ch for ch in s if not ch.isspace() and ch not in "，。！？；、：,.!?;:《》“”‘’「」『』\"'")
        a, g, f = map(verse, (answer, gap, full))
        if not g or not f or g not in f:
            return "review", "poem_reference"
        return ("correct", "match") if a in (g, f) else ("wrong", "mismatch")
    if kind == "riddle":
        correct = norm(answer) in aliases(kind, ref)
        if not correct:
            return "review", "semantic_check"
        return "correct", "match"
    return "wrong", "unknown_kind"


def load_dev_cards() -> dict[str, dict]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dev_ids = manifest["splits"]["dev"]
    calib_ids = set(manifest["splits"]["calib"])
    holdout_ids = set(manifest["splits"]["locked_holdout"])
    assert len(dev_ids) == 28 and not (set(dev_ids) & (calib_ids | holdout_ids))
    cards_map: dict[str, dict] = {}
    for bank in dev_ids:
        cards = json.loads((BANKS / bank / "cards.json").read_text(encoding="utf-8"))
        for pos, c in enumerate(cards, 1):
            if c["kind"] in TARGET_KINDS:
                cards_map[f"bank-{bank}-{pos:02d}"] = c
    assert len(cards_map) == 224
    return cards_map


def overlap_stats(v3_ok: dict[str, bool], t35_ok: dict[str, bool]) -> dict:
    ids = sorted(set(v3_ok) & set(t35_ok))
    both_right = [i for i in ids if v3_ok[i] and t35_ok[i]]
    v3_wrong_35b_right = [i for i in ids if (not v3_ok[i]) and t35_ok[i]]
    v3_right_35b_wrong = [i for i in ids if v3_ok[i] and (not t35_ok[i])]
    both_wrong = [i for i in ids if (not v3_ok[i]) and (not t35_ok[i])]
    return {
        "n": len(ids),
        "v3_correct": len(both_right) + len(v3_right_35b_wrong),
        "qwen4_35b_correct": len(both_right) + len(v3_wrong_35b_right),
        "both_right": len(both_right),
        "v3_wrong_35b_right": len(v3_wrong_35b_right),
        "v3_right_35b_wrong": len(v3_right_35b_wrong),
        "both_wrong": len(both_wrong),
        "rescue_ids": v3_wrong_35b_right,
        "regression_ids": v3_right_35b_wrong,
    }


def main() -> None:
    cards = load_dev_cards()
    raw_lines = [ln.strip() for ln in PREDS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    preds_by_id: dict[str, dict] = {}
    for ln in raw_lines:
        rec = json.loads(ln)
        preds_by_id[rec["id"]] = rec

    assert len(preds_by_id) == 224, f"Expected 224 unique IDs, got {len(preds_by_id)}"
    assert set(preds_by_id.keys()) == set(cards.keys()), "ID mismatch vs Dev-28 text-4!"
    kind_counts = Counter(preds_by_id[i]["kind"] for i in preds_by_id)
    for k in TARGET_KINDS:
        assert kind_counts[k] == 56, f"Expected 56 for {k}, got {kind_counts[k]}"

    details: list[dict] = []
    with SandboxPool(4) as pool:
        for qid in sorted(cards.keys()):
            card = cards[qid]
            pred = preds_by_id[qid]
            kind = card["kind"]
            strict_ans = strip_think_strict(pred.get("content") or "")
            clean_ans = extract_clean(kind, pred.get("content") or "")
            sg, sr = grade_official(card, strict_ans, pool)
            cg, cr = (sg, sr) if clean_ans == strict_ans else grade_official(card, clean_ans, pool)
            details.append({
                "id": qid,
                "kind": kind,
                "strict_grade": sg,
                "strict_reason": sr,
                "clean_grade": cg,
                "clean_reason": cr,
                "finish_reason": pred.get("finish_reason"),
                "latency_ms": pred.get("latency_ms"),
                "prompt_tokens": pred.get("prompt_tokens"),
                "completion_tokens": pred.get("completion_tokens"),
                "reasoning_tokens": pred.get("reasoning_tokens"),
                "has_reasoning": bool(pred.get("reasoning_content")),
                "empty_content": not bool((pred.get("content") or "").strip()),
                "error": pred.get("error"),
                "clean_answer_preview": clean_ans[:120],
            })

    by_kind = {}
    for kind in TARGET_KINDS:
        rows = [r for r in details if r["kind"] == kind]
        sc = sum(r["strict_grade"] == "correct" for r in rows)
        cc = sum(r["clean_grade"] == "correct" for r in rows)
        lats = [float(r["latency_ms"]) for r in rows if r["latency_ms"] is not None]
        toks = [float(r["completion_tokens"]) for r in rows if r["completion_tokens"] is not None]
        rtoks = [float(r["reasoning_tokens"]) for r in rows if r["reasoning_tokens"] is not None]
        by_kind[kind] = {
            "count": 56,
            "strict_correct": sc,
            "strict_acc": round(sc / 56, 4),
            "clean_correct": cc,
            "clean_acc": round(cc / 56, 4),
            "strict_review": sum(r["strict_grade"] == "review" for r in rows),
            "clean_review": sum(r["clean_grade"] == "review" for r in rows),
            "strict_points": round(sc * WEIGHTS[kind] / 56, 4),
            "clean_points": round(cc * WEIGHTS[kind] / 56, 4),
            "points_max": WEIGHTS[kind],
            "p50_ms": percentile(lats, 0.50),
            "p95_ms": percentile(lats, 0.95),
            "avg_completion_tokens": round(statistics.mean(toks), 2) if toks else 0.0,
            "avg_reasoning_tokens": round(statistics.mean(rtoks), 2) if rtoks else 0.0,
            "length_truncated": sum(r["finish_reason"] == "length" for r in rows),
            "errors": sum(bool(r["error"]) for r in rows),
            "empty_content": sum(r["empty_content"] for r in rows),
            "format_errors_clean": sum(r["clean_reason"] in ("syntax", "matrix_format", "empty") for r in rows),
            "sample_failures": [
                {"id": r["id"], "clean_reason": r["clean_reason"], "finish_reason": r["finish_reason"], "tokens": r["completion_tokens"], "preview": r["clean_answer_preview"][:60]}
                for r in rows if r["clean_grade"] != "correct"
            ][:5],
        }

    # Exact per-card overlap vs W9-V3 s080 where per-card JSON exists
    t35_by_id = {r["id"]: (r["clean_grade"] == "correct") for r in details}
    overlap = {}

    v3_arc_path = V3_DIR / "w9g2_arc_shared_deadline_s080.json"
    if v3_arc_path.exists():
        v3_arc = json.loads(v3_arc_path.read_text(encoding="utf-8"))
        arc_fast = {x["id"]: bool(x["fast_ok"]) for x in v3_arc["per_card"]}
        arc_final = {x["id"]: bool(x["final_ok"]) for x in v3_arc["per_card"]}
        overlap["arc_vs_v3_s080_fast"] = overlap_stats(arc_fast, {k: v for k, v in t35_by_id.items() if k in arc_fast})
        overlap["arc_vs_v3_s080_shared4s"] = overlap_stats(arc_final, {k: v for k, v in t35_by_id.items() if k in arc_final})

    v3_code_path = V3_DIR / "w9d3_high_t_codet_dev56_s080.json"
    if v3_code_path.exists():
        v3_code = json.loads(v3_code_path.read_text(encoding="utf-8"))
        code_greedy = {x["id"]: (x["A_c0"] == "correct") for x in v3_code["per_card"]}
        code_codet = {x["id"]: (x["C_codet_k6_repair"] == "correct") for x in v3_code["per_card"]}
        code_oracle6 = {x["id"]: bool(x["oracle_pass6"]) for x in v3_code["per_card"]}
        overlap["code_vs_v3_s080_greedy_c0"] = overlap_stats(code_greedy, {k: v for k, v in t35_by_id.items() if k in code_greedy})
        overlap["code_vs_v3_s080_codet_k6"] = overlap_stats(code_codet, {k: v for k, v in t35_by_id.items() if k in code_codet})
        overlap["code_vs_v3_s080_oracle_pass6"] = overlap_stats(code_oracle6, {k: v for k, v in t35_by_id.items() if k in code_oracle6})

    overlap["poem_riddle_note"] = "No local per-card JSONL for W9-V3 s080 poem/riddle (only eval_v3_s080_summary.json totals: poem=44/56, riddle=26/56)."

    summary = {
        "model": "qwen4-35b-a3b",
        "endpoint": "http://127.0.0.1:18080/v1/chat/completions",
        "host": "RTX3090x2-via-n100",
        "split": "dev",
        "calib_requests": 0,
        "locked_holdout_requests": 0,
        "total_cards_evaluated": 224,
        "concurrency": 4,
        "thinking_mode": "default_on",
        "max_tokens_by_kind": {"poem": 1024, "riddle": 1024, "code": 2048, "arc": 3072},
        "grader": "local Windows eval_dev.py exact grade() + SandboxPool(4)",
        "by_kind": by_kind,
        "strict_total_points": round(sum(v["strict_points"] for v in by_kind.values()), 4),
        "clean_total_points": round(sum(v["clean_points"] for v in by_kind.values()), 4),
        "points_max": 90,
        "math": "N/A (text-only model)",
        "picture": "N/A (text-only model)",
        "cast": "N/A (text-only model)",
        "v3_s080_known_totals": {
            "poem": "44/56 (15.71/20)",
            "riddle": "26/56 (9.29/20, review=30)",
            "code_greedy_eval": "45/56 (24.11/30)",
            "code_greedy_d3": "46/56 (24.64/30)",
            "code_codet_k6": "49/56 (26.25/30)",
            "arc_no_d4": "14/56 (5.00/20)",
            "arc_shared_4s": "17/56 (6.07/20)",
        },
        "overlap_vs_v3_s080": overlap,
    }

    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (PROBE_DIR / "qwen4_35b_dev28_graded_details.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in details) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "by_kind"}, ensure_ascii=False, indent=2))
    print("\n=== BY KIND ===")
    for k, v in by_kind.items():
        print(f"{k:6s}: strict={v['strict_correct']}/56 ({v['strict_points']:.2f}) | clean={v['clean_correct']}/56 ({v['clean_points']:.2f}) | rev={v['clean_review']} | trunc={v['length_truncated']} | err={v['errors']} | empty={v['empty_content']} | avg_tok={v['avg_completion_tokens']:.1f} | p50={v['p50_ms']:.0f}ms p95={v['p95_ms']:.0f}ms")


if __name__ == "__main__":
    main()
