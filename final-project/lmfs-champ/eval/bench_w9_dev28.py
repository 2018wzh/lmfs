"""Paired Dev 28 A/B benchmark runner for Wave 9 (W9-C, W9-D, W9-E, W9-G)."""
from __future__ import annotations

import argparse
import ast
import asyncio
import base64
import hashlib
import io
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts import prompt_protocol as pp
from eval.eval_dev import (
    PublicQuestion,
    clean,
    decode_image,
    grade,
    numeric,
    percentile,
    read_dev,
)
from harness.arc_cpu_solver import solve_arc_cpu
from harness.arc_search import ArcProgramSearch
from harness.cast_ensemble import (
    DEFAULT_CAST_TEMPERATURE,
    DEFAULT_TILE_ORDER,
    choose_tile_with_pick,
    score_cast_ensemble,
)
from harness.code_codet import run_codet
from harness.math_fusion import (
    canonical_ast_signature,
    fuse_math_help_evidence,
    run_math_multi_calc,
    values_close,
)
from harness.math_guard import resolve_math_conflict
from harness.sandbox import SandboxPool, check_ast_compliance
from harness.session import QuestionSession
from harness.solvers import ArcSolver, MathSolver, _extract_public_code_tests, _parse_arc_examples
from serving.backend import GenerationRequest, VLLMBackend

DEFAULT_MODEL = "/data/lmfs2026/wzhgjz/final_project/runs/w8_v25_full_lr8e5_poem15/merged_ep2_s080"
CAST_T_STAR = DEFAULT_CAST_TEMPERATURE  # 2.394996992501495 fixed, never refit on Calib 12


def gpu4_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "4", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def p50_p95(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return round(float(statistics.median(values)), 2), round(float(percentile(values, 0.95)), 2)


def bootstrap_mean_ci(values: list[float], *, n_boot: int = 2000, seed: int = 42) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return [round(lo, 6), round(hi, 6)]


def mask_cast_image(im: Image.Image, revealed_tiles: set[int]) -> str:
    w, h = im.size
    out = Image.new("RGB", im.size, pp.CAST_MASK_HEX)
    for k in revealed_tiles:
        r, c = divmod(k - 1, 3)
        box = (c * w // 3, r * h // 3, (c + 1) * w // 3, (r + 1) * h // 3)
        out.paste(im.crop(box), box)
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _load_dev_by_kind(manifest: Path, banks_dir: Path) -> dict[str, list[tuple[PublicQuestion, dict[str, Any]]]]:
    by_kind: dict[str, list[tuple[PublicQuestion, dict[str, Any]]]] = {k: [] for k in pp.VALID_KINDS}
    for qid, card in read_dev("dev", manifest, banks_dir):
        q = PublicQuestion(qid, card["kind"], card["prompt"], card.get("image") or None)
        by_kind[card["kind"]].append((q, card))
    return by_kind


# ---------------------------------------------------------------------------
# W9-C: Cast 504-State Paired A/B
# ---------------------------------------------------------------------------
async def run_w9c_cast(
    items: list[tuple[PublicQuestion, dict[str, Any]]],
    backend: VLLMBackend,
    pool: SandboxPool,
    out_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    arms = ("A", "B", "C", "D")
    # Per-arm accumulators over 504 states
    correct_504: dict[str, int] = {a: 0 for a in arms}
    per_image_correct: dict[str, list[int]] = {a: [] for a in arms}
    latencies_ms: dict[str, list[float]] = {a: [] for a in arms}
    agreement_dist: dict[str, Counter[int]] = {a: Counter() for a in arms}
    jsds: dict[str, list[float]] = {a: [] for a in arms}
    errors: dict[str, int] = {a: 0 for a in arms}
    state_correct: dict[str, list[bool]] = {a: [] for a in arms}
    pick_sources: Counter[str] = Counter()
    pick_latencies_ms: list[float] = []
    gpu_peak = gpu4_used_mib()

    for img_idx, (q, card) in enumerate(items):
        im = decode_image(q.image).convert("RGB")
        names = pp.parse_cast_candidates(q.prompt)
        img_ok = {a: 0 for a in arms}

        for init_tile in range(1, 10):
            # 1-tile authentic masked image (NEVER unrevealed pixels)
            img_1tile = mask_cast_image(im, {init_tile})
            fixed_tile = next(t for t in DEFAULT_TILE_ORDER if t != init_tile)
            img_2tile_fixed = mask_cast_image(im, {init_tile, fixed_tile})

            # [PICK] step using ONLY the 1-tile masked image
            t_pick0 = time.perf_counter()
            chosen_tile, pick_meta = await choose_tile_with_pick(
                backend.score, q.prompt, img_1tile, revealed_tiles={init_tile}
            )
            pick_ms = (time.perf_counter() - t_pick0) * 1000.0
            pick_latencies_ms.append(pick_ms)
            if chosen_tile == init_tile or not (1 <= chosen_tile <= 9):
                chosen_tile = fixed_tile
                pick_sources["fallback_same_tile"] += 1
            else:
                pick_sources[str(pick_meta.get("source", "unknown"))] += 1
            img_2tile_pick = img_2tile_fixed if chosen_tile == fixed_tile else mask_cast_image(im, {init_tile, chosen_tile})

            configs = (
                ("A", img_2tile_fixed, (0,), 0.0),
                ("B", img_2tile_fixed, (0, 3, 6), 0.0),
                ("C", img_2tile_pick, (0,), pick_ms),
                ("D", img_2tile_pick, (0, 3, 6), pick_ms),
            )
            for arm, img_uri, shifts, extra_ms in configs:
                t0 = time.perf_counter()
                res = await score_cast_ensemble(
                    backend.score,
                    q.prompt,
                    img_uri,
                    names=names,
                    shifts=shifts,
                    temperature=CAST_T_STAR,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0 + extra_ms
                latencies_ms[arm].append(elapsed_ms)
                if res is None:
                    errors[arm] += 1
                    state_correct[arm].append(False)
                    continue
                g, _ = grade(card, res.best_name, pool)
                ok = (g == "correct")
                state_correct[arm].append(ok)
                if ok:
                    correct_504[arm] += 1
                    img_ok[arm] += 1
                agreement_dist[arm][int(res.agreement_3way)] += 1
                jsds[arm].append(float(res.jsd))

        for a in arms:
            per_image_correct[a].append(img_ok[a])

        if (img_idx + 1) % 7 == 0 or img_idx + 1 == len(items):
            gpu_peak = max(gpu_peak, gpu4_used_mib())
            print(
                f"[W9-C] {img_idx+1}/{len(items)} images | "
                + " ".join(f"{a}={correct_504[a]}/{(img_idx+1)*9}" for a in arms),
                flush=True,
            )

    n_imgs = len(items)
    n_states = n_imgs * 9
    base_img_accs = [c / 9.0 for c in per_image_correct["A"]]
    base_states = state_correct["A"]

    arm_reports: dict[str, Any] = {}
    for a in arms:
        img_accs = [c / 9.0 for c in per_image_correct[a]]
        mean_acc = sum(img_accs) / n_imgs if n_imgs else 0.0
        p50, p95 = p50_p95(latencies_ms[a])
        mean_jsd = round(sum(jsds[a]) / len(jsds[a]), 6) if jsds[a] else 0.0
        p95_jsd = round(float(percentile(jsds[a], 0.95)), 6) if jsds[a] else 0.0
        rep: dict[str, Any] = {
            "correct_504": correct_504[a],
            "total_504": n_states,
            "acc_504": round(correct_504[a] / n_states, 6) if n_states else 0.0,
            "image_mean_acc": round(mean_acc, 6),
            "clustered_ci95": bootstrap_mean_ci(img_accs),
            "agreement_3way_dist": {str(k): v for k, v in sorted(agreement_dist[a].items())},
            "mean_jsd": mean_jsd,
            "p95_jsd": p95_jsd,
            "p50_ms": p50,
            "p95_ms": p95,
            "errors": errors[a],
        }
        if a != "A":
            diffs = [x - y for x, y in zip(img_accs, base_img_accs)]
            rescues = sum(1 for x, y in zip(state_correct[a], base_states) if x and not y)
            regressions = sum(1 for x, y in zip(state_correct[a], base_states) if (not x) and y)
            rep["paired_delta_vs_A"] = {
                "mean_image_delta": round(sum(diffs) / n_imgs, 6) if n_imgs else 0.0,
                "clustered_ci95": bootstrap_mean_ci(diffs),
                "rescues_504": rescues,
                "regressions_504": regressions,
                "net_504": rescues - regressions,
            }
        arm_reports[a] = rep

    pick_p50, pick_p95 = p50_p95(pick_latencies_ms)
    report = {
        "task": "W9-C_cast_504_ab",
        "split": "dev",
        "temperature": CAST_T_STAR,
        "images": n_imgs,
        "total_states": n_states,
        "pick_sources": dict(pick_sources),
        "pick_p50_ms": pick_p50,
        "pick_p95_ms": pick_p95,
        "peak_gpu4_mib": gpu_peak,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "arms": arm_reports,
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }
    (out_dir / "w9c_cast_504_ab.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# W9-D: CodeT Dev 56 Paired A/B
# ---------------------------------------------------------------------------
async def run_w9d_code(
    items: list[tuple[PublicQuestion, dict[str, Any]]],
    backend: VLLMBackend,
    pool: SandboxPool,
    out_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    baseline_ok = 0
    codet_ok = 0
    pass4_ok = 0
    rescues = 0
    regressions = 0
    replaced_c0 = 0
    repaired_count = 0
    public_tests_cards = 0
    timeouts = 0
    errors = 0
    baseline_ms_list: list[float] = []
    codet_ms_list: list[float] = []
    rescues_detail: list[dict[str, Any]] = []
    regressions_detail: list[dict[str, Any]] = []
    per_card: list[dict[str, Any]] = []
    gpu_peak = gpu4_used_mib()

    for idx, (q, card) in enumerate(items):
        # Strictly extract ONLY tests visible in q.prompt (NEVER card["reference"]!)
        public_tests = _extract_public_code_tests({"prompt": q.prompt})
        if public_tests:
            public_tests_cards += 1

        captured_c0_c3: list[str] = []
        c0_elapsed_ms: list[float] = []

        async def _gen_many(specs: list[dict[str, Any]]) -> list[str]:
            reqs = [
                GenerationRequest(
                    prompt=s["prompt"],
                    max_tokens=int(s.get("max_tokens", 512)),
                    temperature=float(s.get("temperature", 0.0)),
                )
                for s in specs
            ]
            t_batch = time.perf_counter()
            res_list = await backend.generate_many(reqs, deadline=time.monotonic() + 12.0, max_inflight=6)
            batch_elapsed = (time.perf_counter() - t_batch) * 1000.0
            texts: list[str] = []
            for s, r in zip(specs, res_list):
                if r is None:
                    texts.append("")
                    continue
                cleaned = clean(r.text)
                if cleaned:
                    raw_after = r.text.rsplit("</think>", 1)[-1].strip("\r\n")
                    texts.append(raw_after)
                else:
                    texts.append("")
                if s.get("tag") == "C0":
                    c0_elapsed_ms.append(float(r.elapsed_ms))
            if len(specs) >= 4 and specs[0].get("tag") == "C0":
                captured_c0_c3.extend(texts[:4])
            if not c0_elapsed_ms and specs and specs[0].get("tag") == "C0":
                c0_elapsed_ms.append(batch_elapsed)
            return texts

        async def _verify_matrix(codes: list[str], tests: list[str], timeout_s: float = 1.0, total_timeout_s: float = 2.5):
            return await asyncio.to_thread(
                pool.verify_code_matrix,
                codes,
                tests,
                timeout_s=timeout_s,
                total_timeout_s=total_timeout_s,
            )

        t0 = time.perf_counter()
        try:
            ct = await run_codet(
                q.prompt,
                public_tests,
                _gen_many,
                _verify_matrix,
                budget_s=6.0,
                enable_repair=True,
            )
            ct_ms = (time.perf_counter() - t0) * 1000.0
        except asyncio.TimeoutError:
            timeouts += 1
            ct = None
            ct_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            errors += 1
            ct = None
            ct_ms = (time.perf_counter() - t0) * 1000.0
            per_card.append({"id": q.id, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
            continue

        b_ms = c0_elapsed_ms[0] if c0_elapsed_ms else ct_ms
        baseline_ms_list.append(b_ms)
        codet_ms_list.append(ct_ms)

        # Evaluate C0 baseline and C0..C3 for pass@4 strictly against official hidden grader
        c_codes: list[str] = []
        for raw_c in captured_c0_c3[:4]:
            try:
                sub_code, _, _ = pp.extract_code_submission_with_meta(raw_c, q.prompt)
            except Exception:
                sub_code = pp.strip_markdown_fences(raw_c) if raw_c else ""
            c_codes.append(sub_code)

        c0_code = c_codes[0] if c_codes else ""
        b_grade, b_reason = grade(card, c0_code, pool)
        b_ok = (b_grade == "correct")

        if ct is not None:
            ct_grade, ct_reason = grade(card, ct.code, pool)
            ct_ok = (ct_grade == "correct")
            if ct.replaced_c0:
                replaced_c0 += 1
            if ct.repaired:
                repaired_count += 1
        else:
            ct_grade, ct_reason, ct_ok = "error", "none", False

        # pass@4 across C0..C3
        any_ok = b_ok
        if not any_ok:
            for alt in c_codes[1:]:
                if alt and not check_ast_compliance(alt):
                    ag, _ = grade(card, alt, pool)
                    if ag == "correct":
                        any_ok = True
                        break

        if b_ok:
            baseline_ok += 1
        if ct_ok:
            codet_ok += 1
        if any_ok:
            pass4_ok += 1

        if (not b_ok) and ct_ok:
            rescues += 1
            rescues_detail.append({"id": q.id, "source": ct.source if ct else "", "reason": ct.replace_reason if ct else "", "b_reason": b_reason})
        elif b_ok and (not ct_ok):
            regressions += 1
            regressions_detail.append({"id": q.id, "source": ct.source if ct else "", "reason": ct.replace_reason if ct else "", "ct_reason": ct_reason})

        per_card.append({
            "id": q.id,
            "baseline": b_grade,
            "codet": ct_grade,
            "pass4": any_ok,
            "replaced_c0": bool(ct and ct.replaced_c0),
            "repaired": bool(ct and ct.repaired),
            "source": ct.source if ct else "error",
            "replace_reason": ct.replace_reason if ct else "",
            "tests_used": ct.tests_used if ct else {},
            "codet_ms": round(ct_ms, 1),
        })

        if (idx + 1) % 14 == 0 or idx + 1 == len(items):
            gpu_peak = max(gpu_peak, gpu4_used_mib())
            print(f"[W9-D] {idx+1}/{len(items)} | base={baseline_ok} codet={codet_ok} pass@4={pass4_ok} +{rescues}/-{regressions}", flush=True)

    n = len(items)
    b_p50, b_p95 = p50_p95(baseline_ms_list)
    c_p50, c_p95 = p50_p95(codet_ms_list)
    gate_pass = (pass4_ok >= 48 and codet_ok >= 44 and regressions <= 1)
    report = {
        "task": "W9-D_codet_dev56",
        "split": "dev",
        "total": n,
        "public_tests_available_cards": public_tests_cards,
        "baseline_correct": baseline_ok,
        "baseline_acc": round(baseline_ok / n, 6) if n else 0.0,
        "codet_correct": codet_ok,
        "codet_acc": round(codet_ok / n, 6) if n else 0.0,
        "pass_at_4": pass4_ok,
        "pass_at_4_acc": round(pass4_ok / n, 6) if n else 0.0,
        "rescues": rescues,
        "regressions": regressions,
        "net_gain": rescues - regressions,
        "replaced_c0_count": replaced_c0,
        "repaired_count": repaired_count,
        "codet_gate_pass": gate_pass,
        "codet_gate_rule": "pass@4 >= 48/56 and final >= 44/56 and regressions <= 1",
        "baseline_p50_ms": b_p50,
        "baseline_p95_ms": b_p95,
        "codet_p50_ms": c_p50,
        "codet_p95_ms": c_p95,
        "timeouts": timeouts,
        "errors": errors,
        "peak_gpu4_mib": gpu_peak,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "rescues_detail": rescues_detail,
        "regressions_detail": regressions_detail,
        "per_card": per_card,
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }
    (out_dir / "w9d_codet_dev56.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# W9-E: Math Multi-CALC + Help Fusion Dev 56 Paired A/B
# ---------------------------------------------------------------------------
async def run_w9e_math(
    items: list[tuple[PublicQuestion, dict[str, Any]]],
    backend: VLLMBackend,
    pool: SandboxPool,
    out_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    fast_ok_n = 0
    a_ok_n = 0
    b_ok_n = 0
    c_ok_n = 0
    conflict_n = 0
    help_avail_n = 0
    help_used_n = 0
    help_override_n = 0
    help_raw_ok_on_conflict = 0
    help_fused_ok_on_conflict = 0
    errors = 0
    timeouts = 0
    a_ms_list: list[float] = []
    b_ms_list: list[float] = []
    c_ms_list: list[float] = []
    a_flags: list[bool] = []
    b_flags: list[bool] = []
    c_flags: list[bool] = []
    per_card: list[dict[str, Any]] = []
    gpu_peak = gpu4_used_mib()

    for idx, (q, card) in enumerate(items):
        ref = card["reference"].strip()
        m_ref = re.fullmatch(r"直接作答：([^\n]+)\n求助单选：([A-D])", ref)
        gold_letter = m_ref[2] if m_ref else ""
        hint_text = str(card.get("hint") or "")
        has_help = bool(hint_text and gold_letter and re.search(r"(?m)^\s*A[.、:：)\]]", hint_text))
        if has_help:
            help_avail_n += 1

        try:
            # Shared Fast generation
            t_fast0 = time.perf_counter()
            r_fast = await backend.generate(GenerationRequest("[MATH]\n" + q.prompt, q.image, 32, temperature=0.0))
            fast_ms = (time.perf_counter() - t_fast0) * 1000.0
            fast_val = numeric(r_fast.text)
            fast_ok = (grade(card, fast_val, pool)[0] == "correct")
            if fast_ok:
                fast_ok_n += 1

            # Arm A: 1 Fast + 1 CALC (existing math_guard)
            t_a0 = time.perf_counter()
            r_calc = await backend.generate(
                GenerationRequest(
                    "[CALC]\n" + q.prompt + "\n用 Python 标准库写可执行计算脚本，最后一行是数值表达式或 result 变量，只输出代码。",
                    q.image,
                    160,
                    temperature=0.0,
                )
            )
            calc_code = pp.strip_markdown_fences(clean(r_calc.text))
            calc_res = await asyncio.to_thread(pool.eval_math_calc, calc_code, 2.0) if calc_code else {"status": "failed"}
            calc_val = numeric(str(calc_res.get("result", ""))) if calc_res.get("status") == "done" else ""
            if calc_val:
                a_ans, a_dec, _ = resolve_math_conflict(q.prompt, fast_val, calc_code, calc_val)
            else:
                a_ans, a_dec = fast_val, "keep_fast_invalid_calc"
            a_ms = fast_ms + (time.perf_counter() - t_a0) * 1000.0
            a_ms_list.append(a_ms)
            a_ok = (grade(card, a_ans, pool)[0] == "correct")
            a_flags.append(a_ok)
            if a_ok:
                a_ok_n += 1

            # Arm B: 1 Fast + 4 diverse CALC (run_math_multi_calc, no help)
            t_b0 = time.perf_counter()

            async def _gen_many_math(specs: list[dict[str, Any]]) -> list[str]:
                reqs = [
                    GenerationRequest(
                        prompt=s["prompt"],
                        image=s.get("image"),
                        max_tokens=int(s.get("max_tokens", 384)),
                        temperature=float(s.get("temperature", 0.0)),
                    )
                    for s in specs
                ]
                res_list = await backend.generate_many(reqs, deadline=time.monotonic() + 10.0, max_inflight=4)
                return [clean(r.text) if r is not None else "" for r in res_list]

            async def _eval_calc_wrap(code: str, timeout_s: float) -> dict[str, Any]:
                out = await asyncio.to_thread(pool.eval_math_calc, code, timeout_s)
                if isinstance(out, dict):
                    val = out.get("result") if out.get("status") == "done" else None
                    return {**out, "value": val}
                return {"status": "failed", "value": None}

            b_res = await run_math_multi_calc(
                q.prompt,
                q.image,
                fast_val,
                bool(fast_val),
                _gen_many_math,
                _eval_calc_wrap,
                budget_s=6.0,
            )
            b_ms = fast_ms + (time.perf_counter() - t_b0) * 1000.0
            b_ms_list.append(b_ms)
            b_ans = str(b_res.get("chosen") or "")
            b_ok = (grade(card, b_ans, pool)[0] == "correct")
            b_flags.append(b_ok)
            if b_ok:
                b_ok_n += 1

            # Arm C: Help on conflict (when B reports conflict=True or invalid)
            is_conflict = bool(b_res.get("conflict")) or (not b_res.get("valid"))
            c_ms = b_ms
            c_ok = b_ok
            c_used_help = False
            c_raw_letter = ""
            c_fused_letter = ""
            c_fuse_reason = ""
            if is_conflict:
                conflict_n += 1
                if has_help:
                    t_c0 = time.perf_counter()
                    c_used_help = True
                    help_used_n += 1
                    choice_prompt = pp.build_math_choice_prompt(q.prompt, hint_text)
                    scores = await backend.score(choice_prompt, pp.QWEN35_TOKEN_IDS["math_choice"], q.image)
                    labels = ("A", "B", "C", "D")
                    choice_probs = {lbl: float(scores.probs[i]) for i, lbl in enumerate(labels)}
                    c_raw_letter = max(labels, key=lambda k: choice_probs[k])
                    fused = fuse_math_help_evidence(hint_text, b_res.get("numeric_evidence") or [], choice_probs)
                    c_fused_letter = str(fused.get("best") or c_raw_letter)
                    c_fuse_reason = str(fused.get("reason") or "")
                    if c_fused_letter != c_raw_letter:
                        help_override_n += 1
                    if c_raw_letter == gold_letter:
                        help_raw_ok_on_conflict += 1
                    if c_fused_letter == gold_letter:
                        help_fused_ok_on_conflict += 1
                    c_ok = (c_fused_letter == gold_letter)
                    c_ms += (time.perf_counter() - t_c0) * 1000.0

            c_ms_list.append(c_ms)
            c_flags.append(c_ok)
            if c_ok:
                c_ok_n += 1

            per_card.append({
                "id": q.id,
                "fast_ok": fast_ok,
                "a_ok": a_ok,
                "b_ok": b_ok,
                "c_ok": c_ok,
                "a_decision": a_dec,
                "b_source": b_res.get("source"),
                "conflict": is_conflict,
                "help_used": c_used_help,
                "raw_letter": c_raw_letter,
                "fused_letter": c_fused_letter,
                "fuse_reason": c_fuse_reason,
            })
        except asyncio.TimeoutError:
            timeouts += 1
            a_flags.append(False); b_flags.append(False); c_flags.append(False)
        except Exception as exc:
            errors += 1
            a_flags.append(False); b_flags.append(False); c_flags.append(False)
            per_card.append({"id": q.id, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})

        if (idx + 1) % 14 == 0 or idx + 1 == len(items):
            gpu_peak = max(gpu_peak, gpu4_used_mib())
            print(f"[W9-E] {idx+1}/{len(items)} | fast={fast_ok_n} A={a_ok_n} B={b_ok_n} C={c_ok_n} conflict={conflict_n}", flush=True)

    def _pair(x: list[bool], y: list[bool]) -> dict[str, int]:
        r = sum(1 for a, b in zip(x, y) if a and not b)
        g = sum(1 for a, b in zip(x, y) if (not a) and b)
        return {"rescues": r, "regressions": g, "net_gain": r - g}

    n = len(items)
    a_p50, a_p95 = p50_p95(a_ms_list)
    b_p50, b_p95 = p50_p95(b_ms_list)
    c_p50, c_p95 = p50_p95(c_ms_list)
    report = {
        "task": "W9-E_math_dev56",
        "split": "dev",
        "total": n,
        "fast_correct": fast_ok_n,
        "fast_acc": round(fast_ok_n / n, 6) if n else 0.0,
        "A_baseline": {"correct": a_ok_n, "acc": round(a_ok_n / n, 6) if n else 0.0, "p50_ms": a_p50, "p95_ms": a_p95},
        "B_multi_calc_no_help": {
            "correct": b_ok_n,
            "acc": round(b_ok_n / n, 6) if n else 0.0,
            "vs_A": _pair(b_flags, a_flags),
            "p50_ms": b_p50,
            "p95_ms": b_p95,
        },
        "C_multi_calc_help_on_conflict": {
            "correct": c_ok_n,
            "acc": round(c_ok_n / n, 6) if n else 0.0,
            "vs_A": _pair(c_flags, a_flags),
            "vs_B": _pair(c_flags, b_flags),
            "p50_ms": c_p50,
            "p95_ms": c_p95,
        },
        "conflict_count": conflict_n,
        "conflict_rate": round(conflict_n / n, 6) if n else 0.0,
        "help_available_count": help_avail_n,
        "help_used_count": help_used_n,
        "help_override_count": help_override_n,
        "help_raw_correct_on_conflict": help_raw_ok_on_conflict,
        "help_fused_correct_on_conflict": help_fused_ok_on_conflict,
        "timeouts": timeouts,
        "errors": errors,
        "peak_gpu4_mib": gpu_peak,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "per_card": per_card,
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }
    (out_dir / "w9e_math_dev56.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# W9-G: ARC 4.0s Equal-Budget 4-Arm Dev 56 A/B
# ---------------------------------------------------------------------------
async def run_w9g_arc(
    items: list[tuple[PublicQuestion, dict[str, Any]]],
    backend: VLLMBackend,
    pool: SandboxPool,
    out_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    arm_specs = {
        "A": dict(k=3, enable_cpu_solver=False, enable_feedback_repair=False, d4_max_ops=8),
        "B": dict(k=3, enable_cpu_solver=True, enable_feedback_repair=False, d4_max_ops=8),
        "C": dict(k=8, enable_cpu_solver=True, enable_feedback_repair=False, d4_max_ops=8),
        "D": dict(k=4, enable_cpu_solver=True, enable_feedback_repair=True, d4_max_ops=8),
    }
    arms = ("A", "B", "C", "D")
    fast_ok_n = 0
    correct_n = {a: 0 for a in arms}
    cpu_solved = {a: 0 for a in arms}
    prog_solved = {a: 0 for a in arms}
    d4_rescues = {a: 0 for a in arms}
    timeouts = {a: 0 for a in arms}
    latencies_ms = {a: [] for a in arms}
    flags: dict[str, list[bool]] = {a: [] for a in arms}
    gpu_peak = gpu4_used_mib()

    for idx, (q, card) in enumerate(items):
        # Shared Fast grid (paired across all 4 arms)
        base_solver = ArcSolver(sandbox=pool, search_budget_s=4.0)
        fast_sess = QuestionSession(
            q.id, "arc", backend, solver=base_solver, state={"prompt": q.prompt}, deadline_s=10.0, submit_margin_ms=0.0
        )
        t_f0 = time.perf_counter()
        fast_cand = await base_solver.fast(fast_sess)
        fast_ms = (time.perf_counter() - t_f0) * 1000.0
        fast_ans = fast_cand.answer if fast_cand and fast_cand.valid else ""
        fast_ok = (grade(card, fast_ans, pool)[0] == "correct")
        if fast_ok:
            fast_ok_n += 1

        for arm in arms:
            spec = arm_specs[arm]
            search = ArcProgramSearch(**spec)
            solver = ArcSolver(
                sandbox=pool,
                program_search_fn=search.search_programs,
                d4_vote_fn=search.vote_d4,
                search_budget_s=4.0,
            )
            sess = QuestionSession(
                f"{q.id}-{arm}",
                "arc",
                backend,
                solver=solver,
                state={"prompt": q.prompt},
                deadline_s=4.0,
                submit_margin_ms=0.0,
            )
            t0 = time.perf_counter()
            try:
                vcand = await asyncio.wait_for(solver.verify(sess), timeout=4.2)
            except asyncio.TimeoutError:
                timeouts[arm] += 1
                vcand = None
            finally:
                await sess.cancel_all()
            v_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms[arm].append(fast_ms + v_ms)

            chosen_ans = vcand.answer if (vcand is not None and vcand.valid) else fast_ans
            src = vcand.source if (vcand is not None and vcand.valid) else "fast_fallback"
            ok = (grade(card, chosen_ans, pool)[0] == "correct")
            flags[arm].append(ok)
            if ok:
                correct_n[arm] += 1
            if src == "arc_cpu_solver":
                cpu_solved[arm] += 1
            elif src.startswith("arc_program_search"):
                prog_solved[arm] += 1
            elif src.startswith("arc_d4_vote") and (not fast_ok) and ok:
                d4_rescues[arm] += 1

        if (idx + 1) % 14 == 0 or idx + 1 == len(items):
            gpu_peak = max(gpu_peak, gpu4_used_mib())
            print(
                f"[W9-G] {idx+1}/{len(items)} | fast={fast_ok_n} "
                + " ".join(f"{a}={correct_n[a]}" for a in arms),
                flush=True,
            )

    n = len(items)
    arm_reports: dict[str, Any] = {}
    for a in arms:
        p50, p95 = p50_p95(latencies_ms[a])
        rep: dict[str, Any] = {
            "config": arm_specs[a],
            "correct": correct_n[a],
            "total": n,
            "acc": round(correct_n[a] / n, 6) if n else 0.0,
            "cpu_solved_count": cpu_solved[a],
            "program_solved_count": prog_solved[a],
            "d4_rescues": d4_rescues[a],
            "timeouts": timeouts[a],
            "p50_ms": p50,
            "p95_ms": p95,
        }
        if a != "A":
            r = sum(1 for x, y in zip(flags[a], flags["A"]) if x and not y)
            g = sum(1 for x, y in zip(flags[a], flags["A"]) if (not x) and y)
            rep["vs_A"] = {"rescues": r, "regressions": g, "net_gain": r - g}
        arm_reports[a] = rep

    report = {
        "task": "W9-G_arc_dev56",
        "split": "dev",
        "total": n,
        "budget_s": 4.0,
        "fast_correct": fast_ok_n,
        "fast_acc": round(fast_ok_n / n, 6) if n else 0.0,
        "peak_gpu4_mib": gpu_peak,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "arms": arm_reports,
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }
    (out_dir / "w9g_arc_dev56.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# Wave 1.5 — W9-E2: Math 5-Arm Single-Source [CALC] Paired Dev 56 Bench
# ---------------------------------------------------------------------------
def _calc_ast_parses(code: str) -> bool:
    if not code or not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _raw_calc_majority(
    exec_calcs: list[tuple[int, str, float]],
    fast_val: str,
) -> tuple[str, str]:
    """Raw numeric majority across valid executed CALCs; tie-break CALC0 then Fast."""
    if not exec_calcs:
        return fast_val, "fast_fallback"
    clusters: list[dict[str, Any]] = []
    for idx, val_str, fval in exec_calcs:
        placed = False
        for cl in clusters:
            if values_close(cl["fval"], fval):
                cl["count"] += 1
                cl["min_idx"] = min(cl["min_idx"], idx)
                placed = True
                break
        if not placed:
            clusters.append({"val": val_str, "fval": fval, "count": 1, "min_idx": idx})
    clusters.sort(key=lambda cl: (cl["count"], -cl["min_idx"]), reverse=True)
    if len(clusters) > 1 and clusters[0]["count"] == clusters[1]["count"]:
        # Tie: prefer CALC0 if present in tied top clusters, else Fast if valid.
        tied_count = clusters[0]["count"]
        tied = [cl for cl in clusters if cl["count"] == tied_count]
        for cl in tied:
            if cl["min_idx"] == 0:
                return cl["val"], "raw_tie_calc0"
        if fast_val:
            return fast_val, "raw_tie_fast"
    return clusters[0]["val"], "raw_majority"


async def run_w9e2_math(
    items: list[tuple[PublicQuestion, dict[str, Any]]],
    backend: VLLMBackend,
    pool: SandboxPool,
    out_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    arms = ("A", "B", "C", "D", "E")
    arm_flags: dict[str, list[bool]] = {a: [] for a in arms}
    arm_ok: dict[str, int] = {a: 0 for a in arms}
    arm_ms: dict[str, list[float]] = {a: [] for a in arms}
    fast_ok_n = 0
    oracle_any_calc_ok_n = 0

    calc_parse_ok = 0
    calc_exec_ok = 0
    calc_total_n = 0
    calc_token_counts: list[float] = []
    unique_ast_counts: list[int] = []
    distinct_cluster_counts: list[int] = []

    conflict_n = 0
    help_avail_n = 0
    help_used_unconstrained = 0
    help_override_n = 0
    help_raw_ok_on_conflict = 0
    help_fused_ok_on_conflict = 0

    # Per-bank 2-free-help simulation for Arm E
    bank_help_used: Counter[str] = Counter()
    e_budgeted_ok_n = 0
    e_budgeted_help_used = 0
    e_raw_help_ok_n = 0

    errors = 0
    per_card: list[dict[str, Any]] = []
    gpu_peak = gpu4_used_mib()

    math_solver_k1 = MathSolver(sandbox=pool, math_multi_calc=False, math_help_fusion=True)

    for idx, (q, card) in enumerate(items):
        bank_id = q.id.rsplit("-", 1)[0]
        ref = card["reference"].strip()
        m_ref = re.fullmatch(r"直接作答：([^\n]+)\n求助单选：([A-D])", ref)
        gold_letter = m_ref[2] if m_ref else ""
        hint_text = str(card.get("hint") or "")
        has_help = bool(hint_text and gold_letter and re.search(r"(?m)^\s*A[.、:：)\]]", hint_text))
        if has_help:
            help_avail_n += 1

        try:
            # Shared Fast generation
            t_f0 = time.perf_counter()
            r_fast = await backend.generate(GenerationRequest("[MATH]\n" + q.prompt, q.image, 32, temperature=0.0))
            fast_ms = (time.perf_counter() - t_f0) * 1000.0
            fast_val = numeric(r_fast.text)
            fast_ok = (grade(card, fast_val, pool)[0] == "correct")
            if fast_ok:
                fast_ok_n += 1

            # Arm A: eval_dev reference (1 Fast + 1 CALC via pp.build_math_calc_prompt + math_guard)
            calc_prompt = pp.build_math_calc_prompt(q.prompt)
            t_a0 = time.perf_counter()
            r_calc0 = await backend.generate(GenerationRequest(calc_prompt, q.image, 160, temperature=0.0))
            calc0_code = pp.strip_markdown_fences(clean(r_calc0.text))
            calc0_res = await asyncio.to_thread(pool.eval_math_calc, calc0_code, 2.0) if calc0_code else {"status": "failed"}
            calc0_val = numeric(str(calc0_res.get("result", ""))) if calc0_res.get("status") == "done" else ""
            if calc0_val:
                a_ans, a_dec, _ = resolve_math_conflict(q.prompt, fast_val, calc0_code, calc0_val)
            else:
                a_ans, a_dec = fast_val, "keep_fast_invalid_calc"
            a_ms = fast_ms + (time.perf_counter() - t_a0) * 1000.0
            a_ok = (grade(card, a_ans, pool)[0] == "correct")

            # Arm B: MathSolver K1 via pp.build_math_calc_prompt (parity check vs A)
            t_b0 = time.perf_counter()
            b_sess = QuestionSession(
                f"{q.id}-B",
                "math",
                backend,
                solver=math_solver_k1,
                state={"prompt": q.prompt, "image": q.image, "hint": ""},
                deadline_s=10.0,
                submit_margin_ms=0.0,
            )
            if fast_val:
                from harness.session import Candidate as _Cand

                b_sess.candidates.append(
                    _Cand(answer=fast_val, confidence=0.70, valid=True, source="math_fast", completed_at=time.monotonic(), meta={"mode": "numeric"})
                )
            b_cand = await math_solver_k1.verify(b_sess)
            b_ans = b_cand.answer if (b_cand is not None and b_cand.valid) else fast_val
            b_ms = fast_ms + (time.perf_counter() - t_b0) * 1000.0
            b_ok = (grade(card, b_ans, pool)[0] == "correct")

            # Shared K4 pure-temp CALC generation (reused by Arm C, Arm D, Arm E)
            t_k4_0 = time.perf_counter()
            captured_codes: list[str] = []
            captured_tokens: list[int] = []
            captured_exec: list[tuple[int, str, float]] = []

            async def _gen_many_e2(specs: list[dict[str, Any]]) -> list[str]:
                reqs = [
                    GenerationRequest(
                        prompt=s["prompt"],
                        image=s.get("image"),
                        max_tokens=int(s.get("max_tokens", 160)),
                        temperature=float(s.get("temperature", 0.0)),
                    )
                    for s in specs
                ]
                res_list = await backend.generate_many(reqs, deadline=time.monotonic() + 10.0, max_inflight=4)
                out_texts: list[str] = []
                for r in res_list:
                    if r is None:
                        out_texts.append("")
                        captured_tokens.append(0)
                        continue
                    tids = getattr(r, "token_ids", ()) or ()
                    captured_tokens.append(len(tids) if tids else max(1, len((r.text or "")) // 2))
                    out_texts.append(clean(r.text))
                return out_texts

            async def _eval_calc_e2(code: str, timeout_s: float) -> dict[str, Any]:
                out = await asyncio.to_thread(pool.eval_math_calc, code, timeout_s)
                if isinstance(out, dict):
                    val = out.get("result") if out.get("status") == "done" else None
                    idx_now = len(captured_codes)
                    captured_codes.append(code)
                    v_str = numeric(str(val)) if val is not None else ""
                    if v_str:
                        try:
                            fv = float(v_str)
                            if math.isfinite(fv):
                                captured_exec.append((idx_now, v_str, fv))
                        except (ValueError, TypeError):
                            pass
                    return {**out, "value": val}
                captured_codes.append(code)
                return {"status": "failed", "value": None}

            d_res = await run_math_multi_calc(
                q.prompt,
                q.image,
                fast_val,
                bool(fast_val),
                _gen_many_e2,
                _eval_calc_e2,
                budget_s=6.0,
            )
            k4_ms = fast_ms + (time.perf_counter() - t_k4_0) * 1000.0

            # Diagnostics across the 4 generated CALCs
            calc_total_n += max(4, len(captured_codes))
            calc_token_counts.extend(float(t) for t in captured_tokens)
            ast_sigs_set: set[str] = set()
            for code_i in captured_codes:
                if _calc_ast_parses(code_i):
                    calc_parse_ok += 1
                    ast_sigs_set.add(canonical_ast_signature(code_i))
            calc_exec_ok += len(captured_exec)
            unique_ast_counts.append(len(ast_sigs_set))
            distinct_cluster_counts.append(len(d_res.get("clusters") or []))

            any_calc_ok = any(grade(card, v_str, pool)[0] == "correct" for _, v_str, _ in captured_exec)
            if any_calc_ok:
                oracle_any_calc_ok_n += 1

            # Arm C: K4 raw majority (no math_guard clustering)
            c_ans, c_dec = _raw_calc_majority(captured_exec, fast_val)
            c_ok = (grade(card, c_ans, pool)[0] == "correct")
            c_ms = k4_ms

            # Arm D: K4 + math_guard + conservative clustering
            d_ans = str(d_res.get("chosen") or "")
            d_ok = (grade(card, d_ans, pool)[0] == "correct")
            d_ms = k4_ms

            # Arm E: D + Help A-D on conflict (both unconstrained and 2/bank budget)
            is_conflict = bool(d_res.get("conflict")) or (not d_res.get("valid"))
            e_ms = d_ms
            e_ok = d_ok
            e_raw_ok = d_ok
            e_bud_ok = d_ok
            e_used = False
            e_bud_used = False
            e_raw_letter = ""
            e_fused_letter = ""
            e_fuse_reason = ""
            if is_conflict:
                conflict_n += 1
                if has_help:
                    t_e0 = time.perf_counter()
                    e_used = True
                    help_used_unconstrained += 1
                    choice_prompt = pp.build_math_choice_prompt(q.prompt, hint_text)
                    scores = await backend.score(choice_prompt, pp.QWEN35_TOKEN_IDS["math_choice"], q.image)
                    labels = ("A", "B", "C", "D")
                    choice_probs = {lbl: float(scores.probs[i]) for i, lbl in enumerate(labels)}
                    e_raw_letter = max(labels, key=lambda k: choice_probs[k])
                    fused = fuse_math_help_evidence(hint_text, d_res.get("numeric_evidence") or [], choice_probs)
                    e_fused_letter = str(fused.get("best") or e_raw_letter)
                    e_fuse_reason = str(fused.get("reason") or "")
                    if e_fused_letter != e_raw_letter:
                        help_override_n += 1
                    if e_raw_letter == gold_letter:
                        help_raw_ok_on_conflict += 1
                    if e_fused_letter == gold_letter:
                        help_fused_ok_on_conflict += 1
                    e_raw_ok = (e_raw_letter == gold_letter)
                    e_ok = (e_fused_letter == gold_letter)
                    e_ms += (time.perf_counter() - t_e0) * 1000.0
                    if bank_help_used[bank_id] < 2:
                        bank_help_used[bank_id] += 1
                        e_bud_used = True
                        e_budgeted_help_used += 1
                        e_bud_ok = e_ok

            if e_raw_ok:
                e_raw_help_ok_n += 1
            if e_bud_ok:
                e_budgeted_ok_n += 1

            for arm_k, ok_v, ms_v in (("A", a_ok, a_ms), ("B", b_ok, b_ms), ("C", c_ok, c_ms), ("D", d_ok, d_ms), ("E", e_ok, e_ms)):
                arm_flags[arm_k].append(ok_v)
                arm_ms[arm_k].append(ms_v)
                if ok_v:
                    arm_ok[arm_k] += 1

            per_card.append({
                "id": q.id,
                "fast_ok": fast_ok,
                "oracle_any_calc_ok": any_calc_ok,
                "A": a_ok,
                "B": b_ok,
                "C": c_ok,
                "D": d_ok,
                "E": e_ok,
                "E_raw_help": e_raw_ok,
                "E_budgeted": e_bud_ok,
                "a_dec": a_dec,
                "c_dec": c_dec,
                "d_source": d_res.get("source"),
                "conflict": is_conflict,
                "help_used": e_used,
                "help_budgeted_used": e_bud_used,
                "raw_letter": e_raw_letter,
                "fused_letter": e_fused_letter,
                "fuse_reason": e_fuse_reason,
                "unique_ast": len(ast_sigs_set),
                "distinct_clusters": len(d_res.get("clusters") or []),
            })
        except Exception as exc:
            errors += 1
            for arm_k in arms:
                arm_flags[arm_k].append(False)
            per_card.append({"id": q.id, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})

        if (idx + 1) % 14 == 0 or idx + 1 == len(items):
            gpu_peak = max(gpu_peak, gpu4_used_mib())
            print(
                f"[W9-E2] {idx+1}/{len(items)} | fast={fast_ok_n} "
                + " ".join(f"{a}={arm_ok[a]}" for a in arms)
                + f" oracle4={oracle_any_calc_ok_n}",
                flush=True,
            )

    def _pair_vs(x: list[bool], ref: list[bool]) -> dict[str, int]:
        r = sum(1 for a, b in zip(x, ref) if a and not b)
        g = sum(1 for a, b in zip(x, ref) if (not a) and b)
        return {"rescues": r, "regressions": g, "net_gain": r - g}

    n = len(items)
    tok_p50, tok_p95 = p50_p95(calc_token_counts)
    arm_reports: dict[str, Any] = {}
    for a in arms:
        p50, p95 = p50_p95(arm_ms[a])
        rep: dict[str, Any] = {
            "selected_correct": arm_ok[a],
            "total": n,
            "acc": round(arm_ok[a] / n, 6) if n else 0.0,
            "p50_ms": p50,
            "p95_ms": p95,
        }
        if a != "A":
            rep["vs_A"] = _pair_vs(arm_flags[a], arm_flags["A"])
        arm_reports[a] = rep

    report = {
        "task": "W9-E2_math_dev56",
        "split": "dev",
        "total": n,
        "calc_prompt_protocol": "pp.build_math_calc_prompt",
        "multi_calc_temps": [0.0, 0.20, 0.40, 0.60],
        "multi_calc_max_tokens": 160,
        "fast_correct": fast_ok_n,
        "fast_acc": round(fast_ok_n / n, 6) if n else 0.0,
        "oracle_any_calc_correct": oracle_any_calc_ok_n,
        "oracle_any_calc_acc": round(oracle_any_calc_ok_n / n, 6) if n else 0.0,
        "calc_parse_rate": round(calc_parse_ok / calc_total_n, 6) if calc_total_n else 0.0,
        "calc_execute_rate": round(calc_exec_ok / calc_total_n, 6) if calc_total_n else 0.0,
        "calc_tokens_p50": tok_p50,
        "calc_tokens_p95": tok_p95,
        "unique_ast_count_avg": round(sum(unique_ast_counts) / len(unique_ast_counts), 4) if unique_ast_counts else 0.0,
        "distinct_numeric_clusters_avg": round(sum(distinct_cluster_counts) / len(distinct_cluster_counts), 4) if distinct_cluster_counts else 0.0,
        "arms": arm_reports,
        "E_help_details": {
            "conflict_count": conflict_n,
            "help_available_count": help_avail_n,
            "help_used_unconstrained": help_used_unconstrained,
            "help_used_budget_2_per_bank": e_budgeted_help_used,
            "help_override_count": help_override_n,
            "help_raw_correct_on_conflict": help_raw_ok_on_conflict,
            "help_fused_correct_on_conflict": help_fused_ok_on_conflict,
            "E_unconstrained_raw_help_total_correct": e_raw_help_ok_n,
            "E_budget_2_per_bank_fused_total_correct": e_budgeted_ok_n,
        },
        "errors": errors,
        "peak_gpu4_mib": gpu_peak,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "per_card": per_card,
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }
    (out_dir / "w9e2_math_dev56.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# Wave 1.5 — W9-G2: ARC Shared Single 4.0s Deadline Bench (Dev 56)
# ---------------------------------------------------------------------------
async def run_w9g2_arc_shared(
    items: list[tuple[PublicQuestion, dict[str, Any]]],
    backend: VLLMBackend,
    pool: SandboxPool,
    out_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    deadline_budget_s = 4.0
    fast_ok_n = 0
    final_ok_n = 0
    cpu_solved = 0
    prog_solved = 0
    d4_rescues = 0
    timeouts = 0
    answer_ready_ms_list: list[float] = []
    verify_finished_ms_list: list[float] = []
    cancel_completed_ms_list: list[float] = []
    per_card: list[dict[str, Any]] = []
    gpu_peak = gpu4_used_mib()

    for idx, (q, card) in enumerate(items):
        search = ArcProgramSearch(k=3, enable_cpu_solver=True, enable_feedback_repair=False, d4_max_ops=8)
        solver = ArcSolver(
            sandbox=pool,
            program_search_fn=search.search_programs,
            d4_vote_fn=search.vote_d4,
            search_budget_s=deadline_budget_s,
        )
        sess = QuestionSession(
            f"{q.id}-G2",
            "arc",
            backend,
            solver=solver,
            state={"prompt": q.prompt},
            deadline_s=deadline_budget_s,
            submit_margin_ms=0.0,
        )

        t0 = time.perf_counter()
        # Launch CPU solver concurrently with Fast inside the single 4.0s deadline.
        cpu_task: asyncio.Task[Any] | None = None
        try:
            pairs, test_inp = _parse_arc_examples(q.prompt)
            cpu_task = asyncio.create_task(asyncio.to_thread(solve_arc_cpu, pairs, test_inp, budget_ms=50.0))
        except Exception:
            cpu_task = None

        fast_task = asyncio.create_task(solver.fast(sess))
        answer_ready_ms: float | None = None
        fast_ans = ""
        fast_ok = False
        cpu_ans = ""
        cpu_cand_valid = False

        # Wait for first valid answer (Fast or CPU) or both to finish.
        pending: set[asyncio.Task[Any]] = {fast_task}
        if cpu_task is not None:
            pending.add(cpu_task)
        done_fast = False
        while pending:
            rem_s = max(0.01, deadline_budget_s - (time.perf_counter() - t0))
            finished, pending = await asyncio.wait(pending, timeout=rem_s, return_when=asyncio.FIRST_COMPLETED)
            if not finished:
                break
            for t in finished:
                if t is fast_task:
                    done_fast = True
                    try:
                        fc = t.result()
                    except Exception:
                        fc = None
                    if fc is not None and fc.valid:
                        fast_ans = fc.answer
                        if answer_ready_ms is None:
                            answer_ready_ms = (time.perf_counter() - t0) * 1000.0
                elif t is cpu_task:
                    try:
                        cr = t.result()
                    except Exception:
                        cr = None
                    if cr is not None:
                        try:
                            cpu_ans = pp.grid_to_official_json(pp.compact_to_grid(pp.grid_to_compact(cr["output"])))
                            cpu_cand_valid = True
                            if answer_ready_ms is None:
                                answer_ready_ms = (time.perf_counter() - t0) * 1000.0
                        except Exception:
                            cpu_cand_valid = False

        for p_task in pending:
            p_task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        if fast_ans:
            fast_ok = (grade(card, fast_ans, pool)[0] == "correct")
        if fast_ok:
            fast_ok_n += 1

        chosen_ans = cpu_ans if cpu_cand_valid else fast_ans
        src = "arc_cpu_solver" if cpu_cand_valid else ("arc_fast_grid" if fast_ans else "none")
        timed_out = False

        # If CPU did not already solve, run remaining verify (k=3 + D4) strictly inside remaining shared deadline.
        if not cpu_cand_valid:
            rem_s = max(0.0, deadline_budget_s - (time.perf_counter() - t0))
            if rem_s > 0.05:
                try:
                    vcand = await asyncio.wait_for(solver.verify(sess), timeout=rem_s)
                except asyncio.TimeoutError:
                    vcand = None
                    timed_out = True
                if vcand is not None and vcand.valid:
                    chosen_ans = vcand.answer
                    src = vcand.source
                    if answer_ready_ms is None:
                        answer_ready_ms = (time.perf_counter() - t0) * 1000.0
            else:
                timed_out = True

        verify_finished_ms = (time.perf_counter() - t0) * 1000.0
        if verify_finished_ms > deadline_budget_s * 1000.0:
            timed_out = True

        t_c0 = time.perf_counter()
        await sess.cancel_all()
        cancel_completed_ms = (time.perf_counter() - t_c0) * 1000.0

        if answer_ready_ms is None:
            answer_ready_ms = verify_finished_ms
        answer_ready_ms_list.append(answer_ready_ms)
        verify_finished_ms_list.append(verify_finished_ms)
        cancel_completed_ms_list.append(cancel_completed_ms)

        ok = (grade(card, chosen_ans, pool)[0] == "correct")
        if ok:
            final_ok_n += 1
        if src == "arc_cpu_solver":
            cpu_solved += 1
        elif src.startswith("arc_program_search") or src == "arc_verify_program":
            prog_solved += 1
        elif src.startswith("arc_d4_vote") and (not fast_ok) and ok:
            d4_rescues += 1
        if timed_out:
            timeouts += 1

        per_card.append({
            "id": q.id,
            "fast_ok": fast_ok,
            "final_ok": ok,
            "source": src,
            "timeout": timed_out,
            "answer_ready_ms": round(answer_ready_ms, 2),
            "verify_finished_ms": round(verify_finished_ms, 2),
            "cancel_completed_ms": round(cancel_completed_ms, 2),
        })

        if (idx + 1) % 14 == 0 or idx + 1 == len(items):
            gpu_peak = max(gpu_peak, gpu4_used_mib())
            print(
                f"[W9-G2] {idx+1}/{len(items)} | fast={fast_ok_n} final={final_ok_n} "
                f"cpu={cpu_solved} prog={prog_solved} d4={d4_rescues} to={timeouts}",
                flush=True,
            )

    n = len(items)
    ar_p50, ar_p95 = p50_p95(answer_ready_ms_list)
    vf_p50, vf_p95 = p50_p95(verify_finished_ms_list)
    cc_p50, cc_p95 = p50_p95(cancel_completed_ms_list)
    report = {
        "task": "W9-G2_arc_shared_deadline",
        "split": "dev",
        "total": n,
        "deadline_s": deadline_budget_s,
        "submit_margin_ms": 0.0,
        "fast_correct": fast_ok_n,
        "fast_acc": round(fast_ok_n / n, 6) if n else 0.0,
        "final_correct": final_ok_n,
        "final_acc": round(final_ok_n / n, 6) if n else 0.0,
        "cpu_solved": cpu_solved,
        "prog_solved": prog_solved,
        "d4_rescues": d4_rescues,
        "timeouts": timeouts,
        "answer_ready_p50_ms": ar_p50,
        "answer_ready_p95_ms": ar_p95,
        "verify_finished_p50_ms": vf_p50,
        "verify_finished_p95_ms": vf_p95,
        "cancel_completed_p50_ms": cc_p50,
        "cancel_completed_p95_ms": cc_p95,
        "peak_gpu4_mib": gpu_peak,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "per_card": per_card,
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }
    (out_dir / "w9g2_arc_shared_deadline.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# Wave 1.5 — W9-D2: Code High-T pass@6 Capability Diagnostic (Dev 56)
# ---------------------------------------------------------------------------
async def run_w9d2_code_pass6(
    items: list[tuple[PublicQuestion, dict[str, Any]]],
    backend: VLLMBackend,
    pool: SandboxPool,
    out_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    path_specs = (
        ("C0", 0.0, ""),
        ("C1", 0.35, "\n请用最直接简洁的实现方式完成函数。"),
        ("C2", 0.65, "\n请仔细确认 Python 标准库 API 语义与边界条件。"),
        ("C3", 0.85, "\n请采用一种独立的算法思路实现该函数。"),
        ("C4", 0.95, "\n请写一个最简单清晰的暴力/参考实现，确保语义完全正确。"),
        ("C5", 0.75, "\n请严格核对题目规格、边界输入与返回类型后给出实现。"),
    )
    greedy_ok_n = 0
    pass6_ok_n = 0
    unique_raw_counts: list[int] = []
    unique_ast_counts: list[int] = []
    unique_behavior_counts: list[int] = []
    per_card: list[dict[str, Any]] = []
    gpu_peak = gpu4_used_mib()

    for idx, (q, card) in enumerate(items):
        base_prompt = pp.build_code_prompt(q.prompt)
        reqs = [
            GenerationRequest(
                prompt=base_prompt + hint,
                max_tokens=512,
                temperature=temp,
            )
            for _tag, temp, hint in path_specs
        ]
        res_list = await backend.generate_many(reqs, deadline=time.monotonic() + 18.0, max_inflight=6)

        codes: list[str] = []
        raw_sources: set[str] = set()
        ast_sigs: set[str] = set()
        for r in res_list:
            if r is None:
                codes.append("")
                continue
            cleaned = clean(r.text)
            raw_after = r.text.rsplit("</think>", 1)[-1].strip("\r\n") if cleaned else ""
            try:
                sub_code, _, _ = pp.extract_code_submission_with_meta(raw_after, q.prompt)
            except Exception:
                sub_code = pp.strip_markdown_fences(raw_after) if raw_after else ""
            codes.append(sub_code)
            if sub_code.strip():
                raw_sources.add(sub_code.strip())
                sig = canonical_ast_signature(sub_code)
                if not sig.startswith("invalid:"):
                    ast_sigs.add(sig)

        # Read-only behavioral hash across hidden grader tests for diversity diagnostics ONLY.
        ref_tests = card["reference"].strip()
        behavior_hashes: set[str] = set()
        per_cand_ok: list[bool] = []
        test_lines = ref_tests if isinstance(ref_tests, list) else [
            ln.strip() for ln in str(ref_tests).splitlines() if ln.strip().startswith("assert ")
        ]
        valid_code_indices = [i for i, c in enumerate(codes) if c and not check_ast_compliance(c)]
        mat_by_idx: dict[int, dict[str, Any]] = {}
        if valid_code_indices and test_lines:
            try:
                mat = await asyncio.to_thread(
                    pool.verify_code_matrix,
                    [codes[i] for i in valid_code_indices],
                    test_lines,
                    timeout_s=1.0,
                    total_timeout_s=4.0,
                )
                for i_orig, row in zip(valid_code_indices, mat):
                    mat_by_idx[i_orig] = row
            except Exception:
                mat_by_idx = {}

        for i_c, code in enumerate(codes):
            g, _ = grade(card, code, pool)
            ok = (g == "correct")
            per_cand_ok.append(ok)
            row = mat_by_idx.get(i_c)
            if isinstance(row, dict):
                results_seq = row.get("results") or []
                vec = "".join("1" if (isinstance(x, dict) and x.get("passed")) else "0" for x in results_seq)
                bh = hashlib.sha256((("C" if row.get("crash") else "O") + ":" + vec).encode("utf-8")).hexdigest()[:12]
                behavior_hashes.add(bh)

        g_ok = bool(per_cand_ok and per_cand_ok[0])
        p6_ok = any(per_cand_ok)
        if g_ok:
            greedy_ok_n += 1
        if p6_ok:
            pass6_ok_n += 1

        unique_raw_counts.append(len(raw_sources))
        unique_ast_counts.append(len(ast_sigs))
        unique_behavior_counts.append(len(behavior_hashes))
        per_card.append({
            "id": q.id,
            "greedy_ok": g_ok,
            "pass6_ok": p6_ok,
            "per_path_ok": per_cand_ok,
            "unique_raw_source": len(raw_sources),
            "unique_ast": len(ast_sigs),
            "unique_behavior": len(behavior_hashes),
        })

        if (idx + 1) % 14 == 0 or idx + 1 == len(items):
            gpu_peak = max(gpu_peak, gpu4_used_mib())
            print(
                f"[W9-D2] {idx+1}/{len(items)} | greedy={greedy_ok_n} pass@6={pass6_ok_n} "
                f"uniq_ast={sum(unique_ast_counts)/(idx+1):.2f} uniq_beh={sum(unique_behavior_counts)/(idx+1):.2f}",
                flush=True,
            )

    if pass6_ok_n <= 44:
        verdict = "STOP_GO_V3"
    elif pass6_ok_n <= 47:
        verdict = "DIAG_ONLY"
    else:
        verdict = "REOPEN_CODET"

    n = len(items)
    report = {
        "task": "W9-D2_code_pass6",
        "split": "dev",
        "total": n,
        "paths": [{"tag": t, "temperature": temp} for t, temp, _ in path_specs],
        "greedy_acc": round(greedy_ok_n / n, 6) if n else 0.0,
        "greedy_correct": greedy_ok_n,
        "oracle_pass_at_6": pass6_ok_n,
        "oracle_pass_at_6_acc": round(pass6_ok_n / n, 6) if n else 0.0,
        "unique_raw_source_avg": round(sum(unique_raw_counts) / n, 4) if n else 0.0,
        "unique_ast_avg": round(sum(unique_ast_counts) / n, 4) if n else 0.0,
        "unique_behavior_avg": round(sum(unique_behavior_counts) / n, 4) if n else 0.0,
        "stop_loss_verdict": verdict,
        "peak_gpu4_mib": gpu_peak,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "per_card": per_card,
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }
    (out_dir / "w9d2_code_pass6.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# Wave 1.5 — W9-C2: Cast 504-State Help Value & Trigger Strategy (Dev 28)
# ---------------------------------------------------------------------------
async def run_w9c2_cast_help(
    items: list[tuple[PublicQuestion, dict[str, Any]]],
    backend: VLLMBackend,
    pool: SandboxPool,
    out_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    states: list[dict[str, Any]] = []
    gpu_peak = gpu4_used_mib()

    for img_idx, (q, card) in enumerate(items):
        im = decode_image(q.image).convert("RGB")
        names = pp.parse_cast_candidates(q.prompt)
        bank_id = q.id.rsplit("-", 1)[0]

        for init_tile in range(1, 10):
            fixed_tile = next(t for t in DEFAULT_TILE_ORDER if t != init_tile)
            remaining_tiles = [t for t in range(1, 10) if t not in (init_tile, fixed_tile)]
            # Deterministic official random 3rd-tile reveal per (card_id, init_tile).
            seed_bytes = hashlib.sha256(f"42:{q.id}:{init_tile}".encode("utf-8")).digest()
            rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))
            third_tile = rng.choice(remaining_tiles)

            img_2 = mask_cast_image(im, {init_tile, fixed_tile})
            img_3 = mask_cast_image(im, {init_tile, fixed_tile, third_tile})

            res_1w2 = await score_cast_ensemble(
                backend.score, q.prompt, img_2, names=names, shifts=(0,), temperature=CAST_T_STAR
            )
            res_3w2 = await score_cast_ensemble(
                backend.score, q.prompt, img_2, names=names, shifts=(0, 3, 6), temperature=CAST_T_STAR
            )
            res_1w3 = await score_cast_ensemble(
                backend.score, q.prompt, img_3, names=names, shifts=(0,), temperature=CAST_T_STAR
            )

            ok_1w2 = bool(res_1w2 is not None and grade(card, res_1w2.best_name, pool)[0] == "correct")
            ok_3w2 = bool(res_3w2 is not None and grade(card, res_3w2.best_name, pool)[0] == "correct")
            ok_1w3 = bool(res_1w3 is not None and grade(card, res_1w3.best_name, pool)[0] == "correct")

            top1_conf = float(res_1w2.probs.get(res_1w2.best_name, 0.0)) if res_1w2 is not None else 0.0
            margin_1w2 = float(res_1w2.margin) if res_1w2 is not None else 0.0
            agr_3w2 = int(res_3w2.agreement_3way) if res_3w2 is not None else 0
            jsd_3w2 = float(res_3w2.jsd) if res_3w2 is not None else 1.0

            states.append({
                "id": q.id,
                "bank": bank_id,
                "init_tile": init_tile,
                "third_tile": third_tile,
                "ok_1w2": ok_1w2,
                "ok_3w2": ok_3w2,
                "ok_1w3": ok_1w3,
                "top1_conf": top1_conf,
                "margin_1w2": margin_1w2,
                "agr_3w2": agr_3w2,
                "jsd_3w2": jsd_3w2,
            })

        if (img_idx + 1) % 7 == 0 or img_idx + 1 == len(items):
            gpu_peak = max(gpu_peak, gpu4_used_mib())
            c12 = sum(s["ok_1w2"] for s in states)
            c32 = sum(s["ok_3w2"] for s in states)
            c13 = sum(s["ok_1w3"] for s in states)
            print(f"[W9-C2] {img_idx+1}/{len(items)} | 1w2={c12}/{len(states)} 3w2={c32}/{len(states)} 1w3={c13}/{len(states)}", flush=True)

    n = len(states)
    base_1w2 = sum(s["ok_1w2"] for s in states)
    base_3w2 = sum(s["ok_3w2"] for s in states)
    base_1w3 = sum(s["ok_1w3"] for s in states)

    def _eval_selected(indices: set[int]) -> dict[str, Any]:
        rescues = 0
        regs = 0
        final_ok = 0
        for i, s in enumerate(states):
            if i in indices:
                if s["ok_1w3"]:
                    final_ok += 1
                if (not s["ok_1w2"]) and s["ok_1w3"]:
                    rescues += 1
                elif s["ok_1w2"] and (not s["ok_1w3"]):
                    regs += 1
            else:
                if s["ok_1w2"]:
                    final_ok += 1
        k = len(indices)
        p2 = sum(states[i]["ok_1w2"] for i in indices) / k if k else 0.0
        p3 = sum(states[i]["ok_1w3"] for i in indices) / k if k else 0.0
        return {
            "selected": k,
            "final_correct": final_ok,
            "final_acc": round(final_ok / n, 6) if n else 0.0,
            "help_value": round(p3 - p2, 6),
            "rescues": rescues,
            "regressions_3tile": regs,
            "net_gain": rescues - regs,
        }

    order_A = sorted(range(n), key=lambda i: states[i]["top1_conf"])
    order_B = sorted(range(n), key=lambda i: states[i]["margin_1w2"])
    order_C = sorted(range(n), key=lambda i: (states[i]["agr_3w2"], -states[i]["jsd_3w2"]))

    budgets: dict[str, Any] = {}
    for frac in (0.10, 0.20, 0.30):
        k = max(1, int(round(n * frac)))
        # Random D: mean of 100 seeded draws
        rand_draws = []
        for seed in range(100):
            rr = random.Random(1000 + seed)
            sel = set(rr.sample(range(n), k))
            rand_draws.append(_eval_selected(sel))
        d_mean = {
            "selected": k,
            "final_correct": round(sum(d["final_correct"] for d in rand_draws) / 100.0, 2),
            "final_acc": round(sum(d["final_acc"] for d in rand_draws) / 100.0, 6),
            "help_value": round(sum(d["help_value"] for d in rand_draws) / 100.0, 6),
            "rescues": round(sum(d["rescues"] for d in rand_draws) / 100.0, 2),
            "regressions_3tile": round(sum(d["regressions_3tile"] for d in rand_draws) / 100.0, 2),
            "net_gain": round(sum(d["net_gain"] for d in rand_draws) / 100.0, 2),
        }
        budgets[f"frac_{int(frac*100)}"] = {
            "k": k,
            "A_low_top1_conf": _eval_selected(set(order_A[:k])),
            "B_low_margin": _eval_selected(set(order_B[:k])),
            "C_3way_disagree_jsd": _eval_selected(set(order_C[:k])),
            "D_random_mean100": d_mean,
        }

    # Per-bank <=2 helps/bank budget simulation
    def _per_bank_cap(order: list[int], cap: int = 2) -> set[int]:
        used_bank: Counter[str] = Counter()
        sel: set[int] = set()
        for i in order:
            b = states[i]["bank"]
            if used_bank[b] < cap:
                used_bank[b] += 1
                sel.add(i)
        return sel

    rand_pb_draws = []
    for seed in range(100):
        rr = random.Random(2000 + seed)
        ord_r = list(range(n))
        rr.shuffle(ord_r)
        rand_pb_draws.append(_eval_selected(_per_bank_cap(ord_r, 2)))
    d_pb_mean = {
        "selected": round(sum(d["selected"] for d in rand_pb_draws) / 100.0, 2),
        "final_correct": round(sum(d["final_correct"] for d in rand_pb_draws) / 100.0, 2),
        "final_acc": round(sum(d["final_acc"] for d in rand_pb_draws) / 100.0, 6),
        "help_value": round(sum(d["help_value"] for d in rand_pb_draws) / 100.0, 6),
        "rescues": round(sum(d["rescues"] for d in rand_pb_draws) / 100.0, 2),
        "regressions_3tile": round(sum(d["regressions_3tile"] for d in rand_pb_draws) / 100.0, 2),
        "net_gain": round(sum(d["net_gain"] for d in rand_pb_draws) / 100.0, 2),
    }
    budgets["per_bank_cap_2"] = {
        "A_low_top1_conf": _eval_selected(_per_bank_cap(order_A, 2)),
        "B_low_margin": _eval_selected(_per_bank_cap(order_B, 2)),
        "C_3way_disagree_jsd": _eval_selected(_per_bank_cap(order_C, 2)),
        "D_random_mean100": d_pb_mean,
    }

    c_beats_ab = all(
        budgets[bk]["C_3way_disagree_jsd"]["net_gain"] >= max(
            budgets[bk]["A_low_top1_conf"]["net_gain"],
            budgets[bk]["B_low_margin"]["net_gain"],
        )
        for bk in ("frac_10", "frac_20", "frac_30")
    )
    verdict = "C_BEATS_OR_TIES_AB" if c_beats_ab else "AB_BETTER_OR_MIXED"

    report = {
        "task": "W9-C2_cast_help_value",
        "split": "dev",
        "temperature": CAST_T_STAR,
        "total_states": n,
        "overall_1w2_correct": base_1w2,
        "overall_1w2_acc": round(base_1w2 / n, 6) if n else 0.0,
        "overall_3w2_correct": base_3w2,
        "overall_3w2_acc": round(base_3w2 / n, 6) if n else 0.0,
        "overall_1w3_correct": base_1w3,
        "overall_1w3_acc": round(base_1w3 / n, 6) if n else 0.0,
        "global_help_value": round((base_1w3 - base_1w2) / n, 6) if n else 0.0,
        "budgets": budgets,
        "verdict": verdict,
        "peak_gpu4_mib": gpu_peak,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }
    (out_dir / "w9c2_cast_help_value.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# Wave 1.6 — W9-D3: High-T CodeT K=6 Paired 3-Arm A/B (Dev 56)
# ---------------------------------------------------------------------------
async def run_w9d3_high_t_codet(
    items: list[tuple[PublicQuestion, dict[str, Any]]],
    backend: VLLMBackend,
    pool: SandboxPool,
    out_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    a_ok_n = 0
    b_ok_n = 0
    c_ok_n = 0
    pass6_ok_n = 0
    b_rescues = 0
    b_regressions = 0
    c_rescues = 0
    c_regressions = 0
    b_replaced_c0 = 0
    c_replaced_c0 = 0
    c_repaired_count = 0
    public_tests_cards = 0
    timeouts = 0
    errors = 0
    tests_kept_total: list[int] = []
    bronze_kept_total: list[int] = []
    a_ms_list: list[float] = []
    b_ms_list: list[float] = []
    c_ms_list: list[float] = []
    rescues_detail: list[dict[str, Any]] = []
    regressions_detail: list[dict[str, Any]] = []
    per_card: list[dict[str, Any]] = []
    gpu_peak = gpu4_used_mib()

    for idx, (q, card) in enumerate(items):
        # Strictly extract ONLY tests visible in q.prompt (NEVER card["reference"]!)
        public_tests = _extract_public_code_tests({"prompt": q.prompt})
        if public_tests:
            public_tests_cards += 1

        captured_init_outputs: list[str] = []
        captured_c0_c5: list[str] = []
        c0_elapsed_ms: list[float] = []

        async def _gen_many_c(specs: list[dict[str, Any]]) -> list[str]:
            reqs = [
                GenerationRequest(
                    prompt=s["prompt"],
                    max_tokens=int(s.get("max_tokens", 512)),
                    temperature=float(s.get("temperature", 0.0)),
                )
                for s in specs
            ]
            t_batch = time.perf_counter()
            res_list = await backend.generate_many(reqs, deadline=time.monotonic() + 18.0, max_inflight=9)
            batch_elapsed = (time.perf_counter() - t_batch) * 1000.0
            texts: list[str] = []
            for s, r in zip(specs, res_list):
                if r is None:
                    texts.append("")
                    continue
                cleaned = clean(r.text)
                if cleaned:
                    raw_after = r.text.rsplit("</think>", 1)[-1].strip("\r\n")
                    texts.append(raw_after)
                else:
                    texts.append("")
                if s.get("tag") == "C0":
                    c0_elapsed_ms.append(float(r.elapsed_ms))
            if len(specs) >= 9 and specs[0].get("tag") == "C0" and not captured_init_outputs:
                captured_init_outputs.extend(texts[:9])
                captured_c0_c5.extend(texts[:6])
            if not c0_elapsed_ms and specs and specs[0].get("tag") == "C0":
                c0_elapsed_ms.append(batch_elapsed)
            return texts

        async def _replay_init_outputs(specs: list[dict[str, Any]]) -> list[str]:
            return list(captured_init_outputs[: len(specs)])

        async def _verify_matrix(codes: list[str], tests: list[str], timeout_s: float = 1.0, total_timeout_s: float = 2.5):
            return await asyncio.to_thread(
                pool.verify_code_matrix,
                codes,
                tests,
                timeout_s=timeout_s,
                total_timeout_s=total_timeout_s,
            )

        t_c0 = time.perf_counter()
        try:
            ct_c = await run_codet(
                q.prompt,
                public_tests,
                _gen_many_c,
                _verify_matrix,
                budget_s=6.0,
                enable_repair=True,
                high_temp_k6=True,
            )
            c_ms = (time.perf_counter() - t_c0) * 1000.0
        except asyncio.TimeoutError:
            timeouts += 1
            ct_c = None
            c_ms = (time.perf_counter() - t_c0) * 1000.0
        except Exception as exc:
            errors += 1
            per_card.append({"id": q.id, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
            continue

        t_b0 = time.perf_counter()
        ct_b = None
        if len(captured_init_outputs) >= 9:
            try:
                ct_b = await run_codet(
                    q.prompt,
                    public_tests,
                    _replay_init_outputs,
                    _verify_matrix,
                    budget_s=6.0,
                    enable_repair=False,
                    high_temp_k6=True,
                )
            except asyncio.TimeoutError:
                timeouts += 1
            except Exception:
                errors += 1
        b_ms = (time.perf_counter() - t_b0) * 1000.0

        a_ms = c0_elapsed_ms[0] if c0_elapsed_ms else c_ms
        a_ms_list.append(a_ms)
        b_ms_list.append(b_ms)
        c_ms_list.append(c_ms)

        # Evaluate A (C0 greedy) and oracle_pass_at_6 across C0..C5 strictly against hidden grader
        c_codes: list[str] = []
        for raw_c in captured_c0_c5[:6]:
            try:
                sub_code, _, _ = pp.extract_code_submission_with_meta(raw_c, q.prompt)
            except Exception:
                sub_code = pp.strip_markdown_fences(raw_c) if raw_c else ""
            c_codes.append(sub_code)

        c0_code = c_codes[0] if c_codes else ""
        a_grade, a_reason = grade(card, c0_code, pool)
        a_ok = (a_grade == "correct")

        if ct_b is not None:
            b_grade, b_reason = grade(card, ct_b.code, pool)
            b_ok = (b_grade == "correct")
            if ct_b.replaced_c0:
                b_replaced_c0 += 1
        else:
            b_grade, b_reason, b_ok = "error", "none", False

        if ct_c is not None:
            c_grade, c_reason = grade(card, ct_c.code, pool)
            c_ok = (c_grade == "correct")
            if ct_c.replaced_c0:
                c_replaced_c0 += 1
            if ct_c.repaired:
                c_repaired_count += 1
            tu = ct_c.tests_used or {}
            tests_kept_total.append(int(tu.get("gold", 0)) + int(tu.get("silver", 0)) + int(tu.get("bronze", 0)))
            bronze_kept_total.append(int(tu.get("bronze", 0)))
        else:
            c_grade, c_reason, c_ok = "error", "none", False

        any_ok = a_ok
        if not any_ok:
            for alt in c_codes[1:]:
                if alt and not check_ast_compliance(alt):
                    ag, _ = grade(card, alt, pool)
                    if ag == "correct":
                        any_ok = True
                        break

        if a_ok:
            a_ok_n += 1
        if b_ok:
            b_ok_n += 1
        if c_ok:
            c_ok_n += 1
        if any_ok:
            pass6_ok_n += 1

        if (not a_ok) and b_ok:
            b_rescues += 1
        elif a_ok and (not b_ok):
            b_regressions += 1

        if (not a_ok) and c_ok:
            c_rescues += 1
            rescues_detail.append({"id": q.id, "source": ct_c.source if ct_c else "", "reason": ct_c.replace_reason if ct_c else "", "a_reason": a_reason})
        elif a_ok and (not c_ok):
            c_regressions += 1
            regressions_detail.append({"id": q.id, "source": ct_c.source if ct_c else "", "reason": ct_c.replace_reason if ct_c else "", "c_reason": c_reason})

        per_card.append({
            "id": q.id,
            "A_c0": a_grade,
            "B_codet_k6": b_grade,
            "C_codet_k6_repair": c_grade,
            "oracle_pass6": any_ok,
            "replaced_c0_b": bool(ct_b and ct_b.replaced_c0),
            "replaced_c0_c": bool(ct_c and ct_c.replaced_c0),
            "repaired_c": bool(ct_c and ct_c.repaired),
            "source_c": ct_c.source if ct_c else "error",
            "replace_reason_c": ct_c.replace_reason if ct_c else "",
            "tests_used": ct_c.tests_used if ct_c else {},
            "c_ms": round(c_ms, 1),
        })

        if (idx + 1) % 14 == 0 or idx + 1 == len(items):
            gpu_peak = max(gpu_peak, gpu4_used_mib())
            print(
                f"[W9-D3] {idx+1}/{len(items)} | A={a_ok_n} B={b_ok_n} C={c_ok_n} "
                f"oracle@6={pass6_ok_n} +{c_rescues}/-{c_regressions}",
                flush=True,
            )

    n = len(items)
    a_p50, a_p95 = p50_p95(a_ms_list)
    b_p50, b_p95 = p50_p95(b_ms_list)
    c_p50, c_p95 = p50_p95(c_ms_list)
    gate_pass = (c_ok_n >= 44 and c_regressions <= 1)
    report = {
        "task": "W9-D3_high_t_codet_dev56",
        "split": "dev",
        "total": n,
        "high_temp_k6": True,
        "budget_s": 6.0,
        "public_tests_available_cards": public_tests_cards,
        "oracle_pass_at_6": pass6_ok_n,
        "oracle_pass_at_6_acc": round(pass6_ok_n / n, 6) if n else 0.0,
        "arms": {
            "A_greedy_c0": {
                "correct": a_ok_n,
                "acc": round(a_ok_n / n, 6) if n else 0.0,
                "p50_ms": a_p50,
                "p95_ms": a_p95,
            },
            "B_high_t_codet_k6": {
                "correct": b_ok_n,
                "acc": round(b_ok_n / n, 6) if n else 0.0,
                "rescues": b_rescues,
                "regressions": b_regressions,
                "net_gain": b_rescues - b_regressions,
                "replaced_c0_count": b_replaced_c0,
                "p50_ms": b_p50,
                "p95_ms": b_p95,
            },
            "C_high_t_codet_k6_repair": {
                "correct": c_ok_n,
                "acc": round(c_ok_n / n, 6) if n else 0.0,
                "rescues": c_rescues,
                "regressions": c_regressions,
                "net_gain": c_rescues - c_regressions,
                "replaced_c0_count": c_replaced_c0,
                "repaired_count": c_repaired_count,
                "p50_ms": c_p50,
                "p95_ms": c_p95,
            },
        },
        "rescues": c_rescues,
        "regressions": c_regressions,
        "net_gain": c_rescues - c_regressions,
        "replaced_c0_count": c_replaced_c0,
        "repaired_count": c_repaired_count,
        "tests_kept_avg": round(sum(tests_kept_total) / len(tests_kept_total), 4) if tests_kept_total else 0.0,
        "bronze_tests_kept_avg": round(sum(bronze_kept_total) / len(bronze_kept_total), 4) if bronze_kept_total else 0.0,
        "p50_ms": c_p50,
        "p95_ms": c_p95,
        "timeouts": timeouts,
        "errors": errors,
        "gate_pass": gate_pass,
        "gate_rule": "final >= 44/56 and regressions <= 1",
        "peak_gpu4_mib": gpu_peak,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "rescues_detail": rescues_detail,
        "regressions_detail": regressions_detail,
        "per_card": per_card,
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }
    (out_dir / "w9d3_high_t_codet_dev56.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


# ---------------------------------------------------------------------------
# W9-E3: Math K1 vs K4 + Help A-D Equal-Budget Comparison (Dev 56)
# ---------------------------------------------------------------------------
async def run_w9e3_math_k1_vs_k4_help(
    items: list[tuple[PublicQuestion, dict[str, Any]]],
    backend: VLLMBackend,
    pool: SandboxPool,
    out_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    fast_ok_n = 0
    a_ok_n = 0
    b_raw_ok_n = 0
    b_fused_ok_n = 0
    c_no_help_ok_n = 0
    c_raw_ok_n = 0
    c_fused_ok_n = 0
    b_triggers = 0
    b_help_used = 0
    c_triggers = 0
    c_help_used = 0
    b_bank_used: Counter[str] = Counter()
    c_bank_used: Counter[str] = Counter()
    help_avail_n = 0
    errors = 0
    a_ms_list: list[float] = []
    b_ms_list: list[float] = []
    c_ms_list: list[float] = []
    per_card: list[dict[str, Any]] = []
    gpu_peak = gpu4_used_mib()
    labels = ("A", "B", "C", "D")

    async def _score_help(q: PublicQuestion, hint_text: str) -> dict[str, float]:
        choice_prompt = pp.build_math_choice_prompt(q.prompt, hint_text)
        scores = await backend.score(choice_prompt, pp.QWEN35_TOKEN_IDS["math_choice"], q.image)
        return {lbl: float(scores.probs[i]) for i, lbl in enumerate(labels)}

    for idx, (q, card) in enumerate(items):
        bank_id = q.id.rsplit("-", 1)[0]
        ref = card["reference"].strip()
        m_ref = re.fullmatch(r"直接作答：([^\n]+)\n求助单选：([A-D])", ref)
        gold_letter = m_ref[2] if m_ref else ""
        hint_text = str(card.get("hint") or "")
        has_help = bool(hint_text and gold_letter and re.search(r"(?m)^\s*A[.、:：)\]]", hint_text))
        if has_help:
            help_avail_n += 1

        try:
            # Shared Fast generation
            t_f0 = time.perf_counter()
            r_fast = await backend.generate(GenerationRequest("[MATH]\n" + q.prompt, q.image, 32, temperature=0.0))
            fast_ms = (time.perf_counter() - t_f0) * 1000.0
            fast_val = numeric(r_fast.text)
            fast_valid = bool(fast_val)
            fast_ok = (grade(card, fast_val, pool)[0] == "correct")
            if fast_ok:
                fast_ok_n += 1

            # Arm A: K1 + math_guard (pp.build_math_calc_prompt)
            calc_prompt = pp.build_math_calc_prompt(q.prompt)
            t_a0 = time.perf_counter()
            r_calc0 = await backend.generate(GenerationRequest(calc_prompt, q.image, 160, temperature=0.0))
            calc0_code = pp.strip_markdown_fences(clean(r_calc0.text))
            calc0_res = await asyncio.to_thread(pool.eval_math_calc, calc0_code, 2.0) if calc0_code else {"status": "failed"}
            calc0_val = numeric(str(calc0_res.get("result", ""))) if calc0_res.get("status") == "done" else ""
            calc0_valid = bool(calc0_val)
            if calc0_valid:
                a_ans, a_dec, _ = resolve_math_conflict(q.prompt, fast_val, calc0_code, calc0_val)
            else:
                a_ans, a_dec = fast_val, "keep_fast_invalid_calc"
            a_ms = fast_ms + (time.perf_counter() - t_a0) * 1000.0
            a_ms_list.append(a_ms)
            a_ok = (grade(card, a_ans, pool)[0] == "correct")
            if a_ok:
                a_ok_n += 1

            # Arm B: K1 + Help A-D (trigger when not fast_valid OR not calc_valid OR fast != calc, <=2/bank)
            b_disagree = False
            if fast_valid and calc0_valid:
                try:
                    b_disagree = not values_close(float(fast_val), float(calc0_val))
                except (ValueError, TypeError):
                    b_disagree = (fast_val != calc0_val)
            b_trigger = (not fast_valid) or (not calc0_valid) or b_disagree
            b_raw_ok = a_ok
            b_fused_ok = a_ok
            b_used = False
            b_raw_letter = ""
            b_fused_letter = ""
            b_fuse_reason = ""
            b_ms = a_ms
            if b_trigger:
                b_triggers += 1
                if has_help and b_bank_used[bank_id] < 2:
                    t_bh = time.perf_counter()
                    b_used = True
                    b_help_used += 1
                    b_bank_used[bank_id] += 1
                    b_probs = await _score_help(q, hint_text)
                    b_raw_letter = max(labels, key=lambda k: b_probs[k])
                    b_ev: list[dict[str, Any]] = []
                    if calc0_valid:
                        try:
                            b_ev.append({"value": float(calc0_val), "count": 1, "source": "k1_calc"})
                        except (ValueError, TypeError):
                            pass
                    if fast_valid:
                        try:
                            b_ev.append({"value": float(fast_val), "count": 1, "source": "fast"})
                        except (ValueError, TypeError):
                            pass
                    b_fused = fuse_math_help_evidence(hint_text, b_ev, b_probs)
                    b_fused_letter = str(b_fused.get("best") or b_raw_letter)
                    b_fuse_reason = str(b_fused.get("reason") or "")
                    b_raw_ok = (b_raw_letter == gold_letter)
                    b_fused_ok = (b_fused_letter == gold_letter)
                    b_ms += (time.perf_counter() - t_bh) * 1000.0
            b_ms_list.append(b_ms)
            if b_raw_ok:
                b_raw_ok_n += 1
            if b_fused_ok:
                b_fused_ok_n += 1

            # Arm C: K4 (pp.build_math_calc_prompt, T=0.0/0.2/0.4/0.6) + Help A-D on conflict (<=2/bank)
            t_c0 = time.perf_counter()

            async def _gen_many_e3(specs: list[dict[str, Any]]) -> list[str]:
                reqs = [
                    GenerationRequest(
                        prompt=pp.build_math_calc_prompt(q.prompt),
                        image=s.get("image"),
                        max_tokens=int(s.get("max_tokens", 160)),
                        temperature=float(s.get("temperature", 0.0)),
                    )
                    for s in specs
                ]
                res_list = await backend.generate_many(reqs, deadline=time.monotonic() + 10.0, max_inflight=4)
                return [clean(r.text) if r is not None else "" for r in res_list]

            async def _eval_calc_e3(code: str, timeout_s: float) -> dict[str, Any]:
                out = await asyncio.to_thread(pool.eval_math_calc, code, timeout_s)
                if isinstance(out, dict):
                    val = out.get("result") if out.get("status") == "done" else None
                    return {**out, "value": val}
                return {"status": "failed", "value": None}

            c_res = await run_math_multi_calc(
                q.prompt,
                q.image,
                fast_val,
                fast_valid,
                _gen_many_e3,
                _eval_calc_e3,
                budget_s=6.0,
            )
            c_ans = str(c_res.get("chosen") or "")
            c_no_help_ok = (grade(card, c_ans, pool)[0] == "correct")
            if c_no_help_ok:
                c_no_help_ok_n += 1
            c_trigger = bool(c_res.get("conflict")) or (not c_res.get("valid"))
            c_raw_ok = c_no_help_ok
            c_fused_ok = c_no_help_ok
            c_used = False
            c_raw_letter = ""
            c_fused_letter = ""
            c_fuse_reason = ""
            if c_trigger:
                c_triggers += 1
                if has_help and c_bank_used[bank_id] < 2:
                    c_used = True
                    c_help_used += 1
                    c_bank_used[bank_id] += 1
                    c_probs = await _score_help(q, hint_text)
                    c_raw_letter = max(labels, key=lambda k: c_probs[k])
                    c_fused = fuse_math_help_evidence(hint_text, c_res.get("numeric_evidence") or [], c_probs)
                    c_fused_letter = str(c_fused.get("best") or c_raw_letter)
                    c_fuse_reason = str(c_fused.get("reason") or "")
                    c_raw_ok = (c_raw_letter == gold_letter)
                    c_fused_ok = (c_fused_letter == gold_letter)
            c_ms = fast_ms + (time.perf_counter() - t_c0) * 1000.0
            c_ms_list.append(c_ms)
            if c_raw_ok:
                c_raw_ok_n += 1
            if c_fused_ok:
                c_fused_ok_n += 1

            per_card.append({
                "id": q.id,
                "bank_id": bank_id,
                "fast_ok": fast_ok,
                "a_ok": a_ok,
                "a_decision": a_dec,
                "b_trigger": b_trigger,
                "b_help_used": b_used,
                "b_raw_letter": b_raw_letter,
                "b_fused_letter": b_fused_letter,
                "b_fuse_reason": b_fuse_reason,
                "b_raw_ok": b_raw_ok,
                "b_fused_ok": b_fused_ok,
                "c_no_help_ok": c_no_help_ok,
                "c_trigger": c_trigger,
                "c_help_used": c_used,
                "c_raw_letter": c_raw_letter,
                "c_fused_letter": c_fused_letter,
                "c_fuse_reason": c_fuse_reason,
                "c_raw_ok": c_raw_ok,
                "c_fused_ok": c_fused_ok,
            })
        except Exception as exc:
            errors += 1
            per_card.append({"id": q.id, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})

        if (idx + 1) % 14 == 0 or idx + 1 == len(items):
            gpu_peak = max(gpu_peak, gpu4_used_mib())
            print(
                f"[W9-E3] {idx+1}/{len(items)} | fast={fast_ok_n} A={a_ok_n} "
                f"B(raw={b_raw_ok_n},fused={b_fused_ok_n},help={b_help_used}) "
                f"C(no_help={c_no_help_ok_n},raw={c_raw_ok_n},fused={c_fused_ok_n},help={c_help_used})",
                flush=True,
            )

    n = len(items)
    a_p50, a_p95 = p50_p95(a_ms_list)
    b_p50, b_p95 = p50_p95(b_ms_list)
    c_p50, c_p95 = p50_p95(c_ms_list)
    report = {
        "task": "W9-E3_math_k1_vs_k4_help",
        "split": "dev",
        "total": n,
        "help_cap_per_bank": 2,
        "help_available_count": help_avail_n,
        "fast_correct": fast_ok_n,
        "fast_acc": round(fast_ok_n / n, 6) if n else 0.0,
        "A_k1_math_guard": {
            "correct": a_ok_n,
            "acc": round(a_ok_n / n, 6) if n else 0.0,
            "p50_ms": a_p50,
            "p95_ms": a_p95,
        },
        "B_k1_help_budgeted": {
            "triggers": b_triggers,
            "help_used": b_help_used,
            "by_bank_used": dict(b_bank_used),
            "raw_correct": b_raw_ok_n,
            "raw_acc": round(b_raw_ok_n / n, 6) if n else 0.0,
            "fused_correct": b_fused_ok_n,
            "fused_acc": round(b_fused_ok_n / n, 6) if n else 0.0,
            "p50_ms": b_p50,
            "p95_ms": b_p95,
        },
        "C_k4_help_budgeted": {
            "no_help_correct": c_no_help_ok_n,
            "no_help_acc": round(c_no_help_ok_n / n, 6) if n else 0.0,
            "triggers": c_triggers,
            "help_used": c_help_used,
            "by_bank_used": dict(c_bank_used),
            "raw_correct": c_raw_ok_n,
            "raw_acc": round(c_raw_ok_n / n, 6) if n else 0.0,
            "fused_correct": c_fused_ok_n,
            "fused_acc": round(c_fused_ok_n / n, 6) if n else 0.0,
            "p50_ms": c_p50,
            "p95_ms": c_p95,
        },
        "errors": errors,
        "peak_gpu4_mib": gpu_peak,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "per_card": per_card,
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }
    (out_dir / "w9e3_math_k1_vs_k4_help.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


async def main_async(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_kind = _load_dev_by_kind(args.manifest, args.banks_dir)
    for k in ("cast", "code", "math", "arc"):
        if len(by_kind[k]) != 56:
            raise ValueError(f"Expected 56 Dev cards for {k}, got {len(by_kind[k])}")

    tasks = ["cast", "code", "math", "arc"] if args.task == "all" else [args.task]
    with SandboxPool(4) as pool:
        async with VLLMBackend(args.model, args.port) as backend:
            for t in tasks:
                if t == "cast":
                    res = await run_w9c_cast(by_kind["cast"], backend, pool, args.out_dir)
                    print("SUMMARY W9-C:", json.dumps({a: (v["correct_504"], v["acc_504"], v["p50_ms"]) for a, v in res["arms"].items()}, ensure_ascii=False), flush=True)
                elif t == "code":
                    res = await run_w9d_code(by_kind["code"], backend, pool, args.out_dir)
                    print("SUMMARY W9-D:", json.dumps({k: res[k] for k in ("baseline_correct", "codet_correct", "pass_at_4", "rescues", "regressions", "codet_gate_pass", "codet_p50_ms")}, ensure_ascii=False), flush=True)
                elif t == "math":
                    res = await run_w9e_math(by_kind["math"], backend, pool, args.out_dir)
                    print("SUMMARY W9-E:", json.dumps({"fast": res["fast_correct"], "A": res["A_baseline"]["correct"], "B": res["B_multi_calc_no_help"]["correct"], "C": res["C_multi_calc_help_on_conflict"]["correct"], "conflict": res["conflict_count"], "help_used": res["help_used_count"]}, ensure_ascii=False), flush=True)
                elif t == "arc":
                    res = await run_w9g_arc(by_kind["arc"], backend, pool, args.out_dir)
                    print("SUMMARY W9-G:", json.dumps({"fast": res["fast_correct"], "arms": {a: (v["correct"], v["cpu_solved_count"], v["program_solved_count"], v["d4_rescues"]) for a, v in res["arms"].items()}}, ensure_ascii=False), flush=True)
                elif t == "math_e2":
                    res = await run_w9e2_math(by_kind["math"], backend, pool, args.out_dir)
                    print("SUMMARY W9-E2:", json.dumps({"fast": res["fast_correct"], "oracle4": res["oracle_any_calc_correct"], "arms": {a: v["selected_correct"] for a, v in res["arms"].items()}, "parse_rate": res["calc_parse_rate"], "exec_rate": res["calc_execute_rate"]}, ensure_ascii=False), flush=True)
                elif t == "math_e3":
                    res = await run_w9e3_math_k1_vs_k4_help(by_kind["math"], backend, pool, args.out_dir)
                    print(
                        "SUMMARY W9-E3:",
                        json.dumps({
                            "fast": res["fast_correct"],
                            "A_k1": res["A_k1_math_guard"]["correct"],
                            "B_k1_raw": res["B_k1_help_budgeted"]["raw_correct"],
                            "B_k1_fused": res["B_k1_help_budgeted"]["fused_correct"],
                            "B_help": res["B_k1_help_budgeted"]["help_used"],
                            "C_k4_no_help": res["C_k4_help_budgeted"]["no_help_correct"],
                            "C_k4_raw": res["C_k4_help_budgeted"]["raw_correct"],
                            "C_k4_fused": res["C_k4_help_budgeted"]["fused_correct"],
                            "C_help": res["C_k4_help_budgeted"]["help_used"],
                        }, ensure_ascii=False),
                        flush=True,
                    )
                elif t == "arc_g2":
                    res = await run_w9g2_arc_shared(by_kind["arc"], backend, pool, args.out_dir)
                    print("SUMMARY W9-G2:", json.dumps({k: res[k] for k in ("fast_correct", "final_correct", "cpu_solved", "prog_solved", "d4_rescues", "timeouts", "answer_ready_p50_ms", "verify_finished_p95_ms")}, ensure_ascii=False), flush=True)
                elif t == "code_d2":
                    res = await run_w9d2_code_pass6(by_kind["code"], backend, pool, args.out_dir)
                    print("SUMMARY W9-D2:", json.dumps({k: res[k] for k in ("greedy_correct", "oracle_pass_at_6", "unique_ast_avg", "unique_behavior_avg", "stop_loss_verdict")}, ensure_ascii=False), flush=True)
                elif t == "code_d3":
                    res = await run_w9d3_high_t_codet(by_kind["code"], backend, pool, args.out_dir)
                    print(
                        "SUMMARY W9-D3:",
                        json.dumps({
                            "A": res["arms"]["A_greedy_c0"]["correct"],
                            "B": res["arms"]["B_high_t_codet_k6"]["correct"],
                            "C": res["arms"]["C_high_t_codet_k6_repair"]["correct"],
                            "oracle_pass_at_6": res["oracle_pass_at_6"],
                            "rescues": res["rescues"],
                            "regressions": res["regressions"],
                            "gate_pass": res["gate_pass"],
                        }, ensure_ascii=False),
                        flush=True,
                    )
                elif t == "cast_c2":
                    res = await run_w9c2_cast_help(by_kind["cast"], backend, pool, args.out_dir)
                    print("SUMMARY W9-C2:", json.dumps({k: res[k] for k in ("overall_1w2_correct", "overall_3w2_correct", "overall_1w3_correct", "global_help_value", "verdict")}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("cast", "code", "math", "arc", "math_e2", "math_e3", "arc_g2", "code_d2", "code_d3", "cast_c2", "all"), default="all")
    parser.add_argument("--port", type=int, default=18084)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--manifest", type=Path, default=ROOT / "contracts/split_manifest.json")
    parser.add_argument("--banks-dir", type=Path, default=Path("/data/lmfs2026/wzhgjz/final_project/benchmark/banks"))
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports/w9_wave1")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
