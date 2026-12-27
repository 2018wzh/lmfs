"""Standalone Job R5-B real-GPU benchmark: W7-B ARC (3-way Diverse Search + Progressive D4) & 3 Cast Controls.

Strictly Dev 28 only (`--split dev`, `calib=0`, `locked_holdout=0`).
Boots vLLM once on GPU 4, runs both probes, writes structured JSON reports, and shuts down cleanly.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import base64
import io
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts import prompt_protocol as pp
from eval.eval_dev import (
    arc_examples,
    cast_mask,
    clean,
    decode_image,
    grade,
    percentile,
    public_questions,
    read_dev,
    require_dev,
)
from harness.arc_search import (
    D4_STAGES,
    _build_transformed_arc_prompt,
    _d4_grid_shape,
    invert_d4,
)
from harness.sandbox import SandboxPool, check_ast_compliance
from serving.backend import GenerationRequest, GenerationResult, IMAGE_MARKER, VLLMBackend
from serving.launch_vllm import Server, gpu_mib

CAST_TOKEN_IDS = pp.QWEN35_TOKEN_IDS["cast"]

ARC_PROMPTS_DIVERSE: tuple[tuple[str, float, str], ...] = (
    ("P0_greedy_direct", 0.0, ""),
    (
        "P1_t035_objects_colors_spatial",
        0.35,
        "\n请重点分析网格中的对象、颜色分布与空间关系，仅输出完整的 transform(grid) 函数。",
    ),
    (
        "P2_t065_alt_compositional",
        0.65,
        "\n请尝试另一种或组合变换规则（如对称、平移、填充或重着色），仅输出无副作用的完整 transform(grid) 函数。",
    ),
)


class TempVLLMBackend(VLLMBackend):
    """VLLMBackend subclass allowing explicit per-request sampling temperature without altering serving/backend.py."""

    async def generate_with_temp(
        self,
        request: GenerationRequest,
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> GenerationResult:
        rid = request.request_id
        if rid in self._active:
            raise ValueError("Duplicate active request ID")
        payload: dict[str, Any] = {
            "max_tokens": request.max_tokens,
            "stream": True,
            "request_id": rid,
            "return_token_ids": True,
            "ignore_eos": request.ignore_eos if request.regex is None else False,
            "temperature": temperature,
        }
        if temperature > 0.0:
            payload["top_p"] = top_p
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
                    chunk = (
                        choice.get("text")
                        if request.image is None
                        else choice.get("delta", {}).get("content")
                    )
                    ids = choice.get("token_ids") or []
                    if first is None and (ids or chunk):
                        first = (time.perf_counter() - start) * 1000
                    tokens.extend(ids)
                    text.append(chunk or "")
                    finish = choice.get("finish_reason") or finish
            return GenerationResult(
                rid,
                "".join(text),
                tuple(tokens),
                finish,
                first,
                (time.perf_counter() - start) * 1000,
            )
        finally:
            self._streams.pop(rid, None)
            self._active.pop(rid, None)


def checked_budget(backend: VLLMBackend, processor: Any, prompt: str, max_tokens: int, max_model_len: int, image: str | None = None) -> tuple[int, int]:
    if image is None:
        count = len(backend.tokenizer.encode(prompt, add_special_tokens=False))
    else:
        inputs = processor(
            text=[IMAGE_MARKER + prompt.removeprefix(IMAGE_MARKER)],
            images=[decode_image(image)],
            add_special_tokens=False,
        )
        count = len(inputs["input_ids"][0])
    return count, max(0, min(max_tokens, max_model_len - count))


def normalized_ast_key(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    return ast.dump(tree, include_attributes=False)


def blank_cast_image(image_uri: str) -> str:
    """Mask ALL 9 tiles with official #142236 (zero visual information)."""
    im = decode_image(image_uri)
    out = Image.new("RGB", im.size, pp.CAST_MASK_HEX)
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def load_ep2_baseline(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[row["id"]] = row
    return out


async def run_w7b_arc(
    backend: TempVLLMBackend,
    pool: SandboxPool,
    processor: Any,
    arc_questions: list[Any],
    refs: dict[str, dict[str, Any]],
    ep2_rows: dict[str, dict[str, Any]],
    *,
    max_model_len: int,
    d4_budget_s: float = 12.0,
) -> dict[str, Any]:
    per_question: list[dict[str, Any]] = []
    total_raw_programs = 0
    total_unique_raw = 0
    total_raw_pairs = 0
    dup_raw_pairs = 0
    questions_with_dup_raw = 0
    unique_ast_counts: list[int] = []
    total_valid_ast_progs = 0
    total_passing_progs = 0
    cluster_counts_when_passing: list[int] = []
    c_latencies_ms: list[float] = []
    d_latencies_ms: list[float] = []

    for idx, q in enumerate(arc_questions, 1):
        t0 = time.perf_counter()
        card = refs[q.id]
        pairs, test_input = arc_examples(q.prompt)
        base_prompt = pp.build_arc_program_prompt(q.prompt)
        total_pairs = len(pairs)

        # Generate P0, P1, P2 concurrently
        async def _gen_arm(arm_name: str, temp: float, suffix: str) -> dict[str, Any]:
            prompt = base_prompt + suffix
            ptoks, budget = await asyncio.to_thread(
                checked_budget, backend, processor, prompt, 256, max_model_len, None
            )
            if budget <= 0:
                return {"arm": arm_name, "temperature": temp, "raw": "", "error": "ContextLimit", "prompt_tokens": ptoks, "elapsed_ms": 0.0}
            req = GenerationRequest(prompt, max_tokens=budget)
            try:
                res = await backend.generate_with_temp(req, temperature=temp, top_p=0.95)
                prog = pp.strip_markdown_fences(clean(res.text))
                return {
                    "arm": arm_name,
                    "temperature": temp,
                    "raw": prog,
                    "finish_reason": res.finish_reason,
                    "prompt_tokens": ptoks,
                    "elapsed_ms": res.elapsed_ms,
                }
            except Exception as exc:
                return {"arm": arm_name, "temperature": temp, "raw": "", "error": f"{type(exc).__name__}: {exc}", "prompt_tokens": ptoks, "elapsed_ms": 0.0}

        arms = await asyncio.gather(*(_gen_arm(n, t, s) for n, t, s in ARC_PROMPTS_DIVERSE))

        raw_texts = [a["raw"] for a in arms]
        non_empty_raw = [r.strip() for r in raw_texts if r.strip()]
        total_raw_programs += len(raw_texts)
        total_unique_raw += len(set(r.strip() for r in raw_texts))
        for i in range(len(raw_texts)):
            for j in range(i + 1, len(raw_texts)):
                total_raw_pairs += 1
                if raw_texts[i].strip() == raw_texts[j].strip():
                    dup_raw_pairs += 1
        if len(set(r.strip() for r in raw_texts)) < len(raw_texts):
            questions_with_dup_raw += 1

        ast_keys: set[str] = set()
        clusters: dict[str, dict[str, Any]] = {}
        arm_diags: list[dict[str, Any]] = []
        any_passing = False

        for arm in arms:
            prog = arm["raw"]
            if not prog:
                arm_diags.append({**arm, "status": "empty", "passed": 0, "total": total_pairs})
                continue
            ast_key = normalized_ast_key(prog)
            if ast_key is not None:
                ast_keys.add(ast_key)
                total_valid_ast_progs += 1
            violation = check_ast_compliance(prog)
            if violation:
                arm_diags.append({**arm, "status": "rejected", "ast_error": violation, "passed": 0, "total": total_pairs})
                continue
            res = await asyncio.to_thread(pool.run_arc_program, prog, pairs, test_input, 2.0)
            passed = int(res.get("passed", 0))
            status = str(res.get("status", "failed"))
            diag = {
                "arm": arm["arm"],
                "temperature": arm["temperature"],
                "status": status,
                "passed": passed,
                "total": total_pairs,
                "elapsed_ms": arm["elapsed_ms"],
                "first_failure": res.get("first_failure"),
                "error": res.get("error"),
            }
            if status == "done" and passed == total_pairs:
                try:
                    out_json = pp.grid_to_official_json(
                        pp.compact_to_grid(pp.grid_to_compact(res["test_output"]))
                    )
                    any_passing = True
                    total_passing_progs += 1
                    entry = clusters.setdefault(out_json, {"count": 0, "arms": []})
                    entry["count"] += 1
                    entry["arms"].append(arm["arm"])
                    diag["test_output"] = out_json
                except (KeyError, ValueError, TypeError):
                    diag["status"] = "invalid_output_grid"
            arm_diags.append(diag)

        unique_ast_counts.append(len(ast_keys))
        if clusters:
            cluster_counts_when_passing.append(len(clusters))
            best_key, best_entry = max(
                clusters.items(),
                key=lambda kv: (kv[1]["count"], -ARC_PROMPTS_DIVERSE.index(next(a for a in ARC_PROMPTS_DIVERSE if a[0] == kv[1]["arms"][0]))),
            )
            c_answer = best_key
            c_source = "program_search_consensus"
        else:
            c_answer = ""
            c_source = "no_passing_program"

        c_ms = (time.perf_counter() - t0) * 1000
        c_latencies_ms.append(c_ms)

        # Fallback to Ep2 fast answer for scoring C if no passing program (just like harness),
        # AND also record pure C (only passing program).
        ep2 = ep2_rows.get(q.id, {})
        ep2_fast = ep2.get("fast", "")
        ep2_final = ep2.get("final", "")
        ep2_fast_grade = ep2.get("fast_grade", grade(card, ep2_fast, pool)[0])
        ep2_final_grade = ep2.get("final_grade", grade(card, ep2_final, pool)[0])

        c_effective = c_answer if c_answer else ep2_fast
        c_pure_grade, c_pure_reason = grade(card, c_answer, pool)
        c_grade, c_reason = grade(card, c_effective, pool)

        # D: C + Progressive 2->4->8 D4 Transduction Voting (when C yields no 100%-passing program)
        d_answer = c_answer
        d_source = c_source
        d4_meta: dict[str, Any] = {"invoked": False}
        d_extra_start = time.perf_counter()
        if not c_answer:
            d4_meta["invoked"] = True
            votes: Counter[str] = Counter()
            ops_attempted: list[str] = []
            stage_completed = 0
            deadline = time.monotonic() + d4_budget_s
            for stage in D4_STAGES:
                if time.monotonic() >= deadline:
                    break
                for op in stage:
                    rem = deadline - time.monotonic()
                    if rem < 0.05:
                        break
                    ops_attempted.append(op)
                    t_prompt = _build_transformed_arc_prompt(pairs, test_input, op)
                    shape = _d4_grid_shape(pairs, test_input, op)
                    regex = None
                    max_tok = 256
                    if shape is not None:
                        h, w = shape
                        regex = rf"[0-9]{{{w}}}(?:\n[0-9]{{{w}}}){{{h - 1}}}"
                        max_tok = min(1024, h * w + h + 16)
                    ptoks, budget = await asyncio.to_thread(
                        checked_budget, backend, processor, t_prompt, max_tok, max_model_len, None
                    )
                    if budget <= 0:
                        continue
                    try:
                        res = await asyncio.wait_for(
                            backend.generate_with_temp(
                                GenerationRequest(t_prompt, max_tokens=budget, regex=regex),
                                temperature=0.0,
                            ),
                            timeout=max(0.05, rem),
                        )
                        pred_grid = pp.compact_to_grid(clean(res.text))
                        canonical = invert_d4(pred_grid, op)
                        key = pp.grid_to_official_json(canonical)
                        votes[key] += 1
                    except (asyncio.TimeoutError, ValueError, TypeError, Exception):
                        continue
                stage_completed = len(ops_attempted)
                # Progressive early stop on unanimous stage-2 (2/2) or strong stage-4 (>=3/4)
                if votes:
                    _, top_cnt = votes.most_common(1)[0]
                    if stage_completed == 2 and top_cnt == 2:
                        break
                    if stage_completed == 4 and top_cnt >= 3:
                        break
            d4_meta.update(
                stage_completed=stage_completed,
                ops_attempted=ops_attempted,
                valid_votes=sum(votes.values()),
                vote_counts=dict(votes),
                elapsed_ms=(time.perf_counter() - d_extra_start) * 1000,
            )
            if votes:
                d_answer, _ = votes.most_common(1)[0]
                d_source = f"d4_vote_{stage_completed}"
        d_ms = c_ms + (time.perf_counter() - d_extra_start) * 1000
        d_latencies_ms.append(d_ms)

        d_effective = d_answer if d_answer else ep2_fast
        d_grade, d_reason = grade(card, d_effective, pool)
        d_pure_grade, d_pure_reason = grade(card, d_answer, pool)

        per_question.append(
            {
                "id": q.id,
                "ep2_fast_grade": ep2_fast_grade,
                "ep2_final_grade": ep2_final_grade,
                "c_pure_grade": c_pure_grade,
                "c_grade": c_grade,
                "c_source": c_source,
                "c_ms": round(c_ms, 2),
                "d_pure_grade": d_pure_grade,
                "d_grade": d_grade,
                "d_source": d_source,
                "d_ms": round(d_ms, 2),
                "any_passing_program": any_passing,
                "unique_raw_count": len(set(r.strip() for r in raw_texts)),
                "unique_ast_count": len(ast_keys),
                "cluster_count": len(clusters),
                "clusters": {k: v["count"] for k, v in clusters.items()},
                "arms": arm_diags,
                "d4": d4_meta,
            }
        )
        if idx % 8 == 0 or idx == len(arc_questions):
            print(
                f"[W7-B ARC] {idx}/{len(arc_questions)} | "
                f"C={sum(r['c_grade']=='correct' for r in per_question)} "
                f"D={sum(r['d_grade']=='correct' for r in per_question)} "
                f"pass_q={sum(r['any_passing_program'] for r in per_question)}",
                flush=True,
            )

    def _delta(rows: list[dict[str, Any]], key: str, ref_key: str) -> dict[str, int]:
        rescues = sum(r[ref_key] != "correct" and r[key] == "correct" for r in rows)
        regressions = sum(r[ref_key] == "correct" and r[key] != "correct" for r in rows)
        return {"rescues": rescues, "regressions": regressions, "net": rescues - regressions}

    n = len(per_question)
    a_correct = sum(r["ep2_fast_grade"] == "correct" for r in per_question)
    b_correct = sum(r["ep2_final_grade"] == "correct" for r in per_question)
    c_correct = sum(r["c_grade"] == "correct" for r in per_question)
    c_pure_correct = sum(r["c_pure_grade"] == "correct" for r in per_question)
    d_correct = sum(r["d_grade"] == "correct" for r in per_question)
    d_pure_correct = sum(r["d_pure_grade"] == "correct" for r in per_question)

    return {
        "split": "dev",
        "total_questions": n,
        "arms": {
            "A_ep2_fast": {"correct": a_correct, "accuracy": a_correct / n},
            "B_ep2_final": {"correct": b_correct, "accuracy": b_correct / n},
            "C_3way_diverse_search": {
                "correct": c_correct,
                "accuracy": c_correct / n,
                "pure_search_correct": c_pure_correct,
                "vs_ep2_fast": _delta(per_question, "c_grade", "ep2_fast_grade"),
                "vs_ep2_final": _delta(per_question, "c_grade", "ep2_final_grade"),
                "p50_ms": round(statistics.median(c_latencies_ms), 2),
                "p95_ms": round(percentile(c_latencies_ms, 0.95), 2),
            },
            "D_C_plus_progressive_d4": {
                "correct": d_correct,
                "accuracy": d_correct / n,
                "pure_d_correct": d_pure_correct,
                "vs_ep2_fast": _delta(per_question, "d_grade", "ep2_fast_grade"),
                "vs_ep2_final": _delta(per_question, "d_grade", "ep2_final_grade"),
                "vs_C": _delta(per_question, "d_grade", "c_grade"),
                "p50_ms": round(statistics.median(d_latencies_ms), 2),
                "p95_ms": round(percentile(d_latencies_ms, 0.95), 2),
                "d4_invoked_count": sum(1 for r in per_question if r["d4"]["invoked"]),
            },
        },
        "diversity_and_verification": {
            "r5_baseline_dup_rate": 0.6923,
            "raw_program_count": total_raw_programs,
            "raw_unique_program_count_sum": total_unique_raw,
            "raw_dup_rate_token_slot": round(1.0 - (total_unique_raw / max(1, total_raw_programs)), 4),
            "raw_pairwise_dup_rate": round(dup_raw_pairs / max(1, total_raw_pairs), 4),
            "questions_with_any_raw_dup": questions_with_dup_raw,
            "questions_with_any_raw_dup_rate": round(questions_with_dup_raw / n, 4),
            "mean_unique_ast_per_question": round(statistics.mean(unique_ast_counts), 4),
            "valid_ast_program_rate": round(total_valid_ast_progs / max(1, total_raw_programs), 4),
            "program_full_train_pass_count": total_passing_progs,
            "program_full_train_pass_rate": round(total_passing_progs / max(1, total_raw_programs), 4),
            "question_any_pass_count": sum(r["any_passing_program"] for r in per_question),
            "question_any_pass_rate": round(sum(r["any_passing_program"] for r in per_question) / n, 4),
            "mean_test_output_clusters_when_passing": round(statistics.mean(cluster_counts_when_passing), 4) if cluster_counts_when_passing else 0.0,
            "multi_cluster_questions": sum(1 for c in cluster_counts_when_passing if c > 1),
        },
        "per_question": per_question,
    }


async def run_cast_controls(
    backend: TempVLLMBackend,
    pool: SandboxPool,
    cast_questions: list[Any],
    refs: dict[str, dict[str, Any]],
    *,
    seed: int = 20261222,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(cast_questions)

    # Pre-compute official 2-tile masked image and all-blank image for each question
    masked_images: list[str] = []
    blank_images: list[str] = []
    visible_tiles_list: list[list[int]] = []
    for q in cast_questions:
        m_uri, tiles, _ = cast_mask(q.id, q.image)
        masked_images.append(m_uri)
        blank_images.append(blank_cast_image(q.image))
        visible_tiles_list.append(tiles)

    per_question: list[dict[str, Any]] = []
    orig_correct = 0
    shuf_correct = 0
    shuf_consistent = 0
    blank_correct = 0
    swap_correct = 0
    orig_top1_probs: list[float] = []
    shuf_top1_probs: list[float] = []
    blank_top1_probs: list[float] = []
    swap_top1_probs: list[float] = []
    orig_letters: Counter[str] = Counter()
    shuf_letters: Counter[str] = Counter()
    blank_letters: Counter[str] = Counter()
    swap_letters: Counter[str] = Counter()

    for i, q in enumerate(cast_questions):
        card = refs[q.id]
        names = pp.parse_cast_candidates(q.prompt)
        orig_prompt = pp.build_cast_prompt(q.prompt)

        # Control 1: deterministic permutation of A-I option labels
        perm = list(range(len(names)))
        rng.shuffle(perm)
        shuffled_names = [names[idx] for idx in perm]
        shuf_prompt = pp.build_cast_prompt(q.prompt, candidates=shuffled_names)

        # Query all 4 conditions on the same live model
        s_orig = await backend.score(orig_prompt, CAST_TOKEN_IDS, masked_images[i])
        s_shuf = await backend.score(shuf_prompt, CAST_TOKEN_IDS, masked_images[i])
        s_blank = await backend.score(orig_prompt, CAST_TOKEN_IDS, blank_images[i])
        s_swap = await backend.score(orig_prompt, CAST_TOKEN_IDS, masked_images[(i + 1) % n])

        def _pick(scores, cand_names):
            letter_idx = scores.top1 - 32
            return pp.CAST_LABELS[letter_idx], cand_names[letter_idx], max(scores.probs)

        o_let, o_ans, o_p = _pick(s_orig, names)
        c1_let, c1_ans, c1_p = _pick(s_shuf, shuffled_names)
        c2_let, c2_ans, c2_p = _pick(s_blank, names)
        c3_let, c3_ans, c3_p = _pick(s_swap, names)

        o_g, _ = grade(card, o_ans, pool)
        c1_g, _ = grade(card, c1_ans, pool)
        c2_g, _ = grade(card, c2_ans, pool)
        c3_g, _ = grade(card, c3_ans, pool)

        orig_correct += o_g == "correct"
        shuf_correct += c1_g == "correct"
        shuf_consistent += o_ans == c1_ans
        blank_correct += c2_g == "correct"
        swap_correct += c3_g == "correct"

        orig_top1_probs.append(o_p)
        shuf_top1_probs.append(c1_p)
        blank_top1_probs.append(c2_p)
        swap_top1_probs.append(c3_p)

        orig_letters[o_let] += 1
        shuf_letters[c1_let] += 1
        blank_letters[c2_let] += 1
        swap_letters[c3_let] += 1

        per_question.append(
            {
                "id": q.id,
                "visible_tiles": visible_tiles_list[i],
                "original": {"letter": o_let, "answer": o_ans, "top1_prob": round(o_p, 4), "grade": o_g},
                "control1_option_shuffle": {
                    "perm": perm,
                    "letter": c1_let,
                    "answer": c1_ans,
                    "top1_prob": round(c1_p, 4),
                    "grade": c1_g,
                    "same_character_as_orig": o_ans == c1_ans,
                },
                "control2_all_blank": {"letter": c2_let, "answer": c2_ans, "top1_prob": round(c2_p, 4), "grade": c2_g},
                "control3_swapped_image": {
                    "swapped_from_id": cast_questions[(i + 1) % n].id,
                    "letter": c3_let,
                    "answer": c3_ans,
                    "top1_prob": round(c3_p, 4),
                    "grade": c3_g,
                },
            }
        )
        if (i + 1) % 14 == 0 or (i + 1) == n:
            print(
                f"[Cast Controls] {i+1}/{n} | "
                f"orig={orig_correct} shuf={shuf_correct} consist={shuf_consistent} "
                f"blank={blank_correct} swap={swap_correct}",
                flush=True,
            )

    return {
        "split": "dev",
        "seed": seed,
        "total_questions": n,
        "random_baseline_accuracy": round(1.0 / 9.0, 4),
        "conditions": {
            "original_2tile": {
                "correct": orig_correct,
                "accuracy": round(orig_correct / n, 4),
                "mean_top1_prob": round(statistics.mean(orig_top1_probs), 4),
                "letter_hist": dict(sorted(orig_letters.items())),
            },
            "control1_option_shuffle": {
                "correct": shuf_correct,
                "accuracy": round(shuf_correct / n, 4),
                "mean_top1_prob": round(statistics.mean(shuf_top1_probs), 4),
                "character_consistency_count": shuf_consistent,
                "character_consistency_rate": round(shuf_consistent / n, 4),
                "letter_hist": dict(sorted(shuf_letters.items())),
            },
            "control2_all_blank": {
                "correct": blank_correct,
                "accuracy": round(blank_correct / n, 4),
                "mean_top1_prob": round(statistics.mean(blank_top1_probs), 4),
                "letter_hist": dict(sorted(blank_letters.items())),
            },
            "control3_swapped_wrong_image": {
                "correct": swap_correct,
                "accuracy": round(swap_correct / n, 4),
                "mean_top1_prob": round(statistics.mean(swap_top1_probs), 4),
                "letter_hist": dict(sorted(swap_letters.items())),
            },
        },
        "per_question": per_question,
    }


async def main_async(args: argparse.Namespace) -> None:
    require_dev(args.split)
    questions = public_questions(args.split, args.manifest, args.banks)
    refs = dict(read_dev(args.split, args.manifest, args.banks))
    arc_questions = [q for q in questions if q.kind == "arc"]
    cast_questions = [q for q in questions if q.kind == "cast"]
    assert len(arc_questions) == 56 and len(cast_questions) == 56
    ep2_rows = load_ep2_baseline(args.ep2_details)

    from transformers import AutoProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)

    args.arc_out.parent.mkdir(parents=True, exist_ok=True)
    args.cast_out.parent.mkdir(parents=True, exist_ok=True)
    server_log = args.arc_out.parent / "bench_r5_probes_vllm.log"

    t_start = time.perf_counter()
    with SandboxPool(4) as pool:
        async with Server(args.port, server_log, args.model, args.max_model_len) as server:
            async with TempVLLMBackend(args.model, args.port, tokenizer=tokenizer) as backend:
                await backend.warmup()
                print(
                    f"[bench_r5_probes] vLLM ready in {server.startup_s:.1f}s on GPU 4 ({gpu_mib()} MiB)",
                    flush=True,
                )
                arc_report = await run_w7b_arc(
                    backend,
                    pool,
                    processor,
                    arc_questions,
                    refs,
                    ep2_rows,
                    max_model_len=args.max_model_len,
                    d4_budget_s=args.d4_budget_s,
                )
                cast_report = await run_cast_controls(
                    backend,
                    pool,
                    cast_questions,
                    refs,
                    seed=args.seed,
                )
                arc_report["model"] = args.model
                arc_report["server_startup_s"] = round(server.startup_s or 0.0, 2)
                arc_report["total_requests"] = backend.request_count
                cast_report["model"] = args.model
                cast_report["total_requests"] = backend.request_count

    elapsed = round(time.perf_counter() - t_start, 2)
    arc_report["bench_elapsed_s"] = elapsed
    cast_report["bench_elapsed_s"] = elapsed
    arc_report["final_gpu_mib"] = gpu_mib()
    cast_report["final_gpu_mib"] = gpu_mib()

    args.arc_out.write_text(json.dumps(arc_report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    args.cast_out.write_text(json.dumps(cast_report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    print("=== W7-B ARC SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in arc_report.items() if k != "per_question"}, ensure_ascii=False, indent=2), flush=True)
    print("=== CAST CONTROLS SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in cast_report.items() if k != "per_question"}, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--manifest", type=Path, default=ROOT / "contracts/split_manifest.json")
    p.add_argument("--banks", type=Path, default=ROOT / "benchmark/banks")
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=18084)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--d4-budget-s", type=float, default=12.0)
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--ep2-details", type=Path, default=None)
    p.add_argument("--arc-out", type=Path, default=ROOT / "reports/w7b_arc_dev_benchmark.json")
    p.add_argument("--cast-out", type=Path, default=ROOT / "reports/r5_cast_controls.json")
    args = p.parse_args()
    require_dev(args.split)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
