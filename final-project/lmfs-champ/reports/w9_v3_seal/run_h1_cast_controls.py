"""H1 Dev 56 Cast Controls + Inherited T* Calibration Probe (zero refit, zero Holdout)."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import prompt_protocol as pp
from eval.bench_r5_probes import blank_cast_image
from eval.eval_dev import cast_mask, grade, public_questions, read_dev, require_dev
from harness.calibration import apply_temperature
from harness.sandbox import SandboxPool
from serving.backend import VLLMBackend

CAST_TOKEN_IDS = pp.QWEN35_TOKEN_IDS["cast"]
INHERITED_T_STAR = 2.394996992501495


def compute_cal_metrics(
    logprobs_list: list[list[float]],
    targets: list[int],
    temperature: float,
    n_bins: int = 10,
) -> dict[str, Any]:
    n = len(targets)
    nll_sum = 0.0
    brier_sum = 0.0
    correct = 0
    hi_total = 0
    hi_err = 0
    top1_probs: list[float] = []
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]

    for lp, y in zip(logprobs_list, targets):
        probs = apply_temperature(lp, temperature)
        p_y = max(probs[y], 1e-15)
        nll_sum -= math.log(p_y)
        brier_sum += sum((p - (1.0 if i == y else 0.0)) ** 2 for i, p in enumerate(probs))
        pred = max(range(len(probs)), key=lambda i: probs[i])
        conf = probs[pred]
        hit = int(pred == y)
        correct += hit
        top1_probs.append(conf)
        if conf >= 0.8:
            hi_total += 1
            hi_err += 1 - hit
        b = min(n_bins - 1, int(conf * n_bins))
        bins[b].append((conf, hit))

    ece = 0.0
    for bucket in bins:
        if bucket:
            avg_conf = sum(c for c, _ in bucket) / len(bucket)
            avg_acc = sum(h for _, h in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_acc - avg_conf)

    return {
        "temperature": temperature,
        "n_samples": n,
        "correct": correct,
        "accuracy": round(correct / n, 4),
        "nll": round(nll_sum / n, 6),
        "brier": round(brier_sum / n, 6),
        "ece": round(ece, 6),
        "mean_top1_prob": round(sum(top1_probs) / n, 4),
        "hiconf_08_count": hi_total,
        "hiconf_08_err_count": hi_err,
        "hiconf_08_err": round(hi_err / hi_total, 4) if hi_total else 0.0,
    }


def _target_index(card: dict[str, Any], names: list[str]) -> int:
    ref = str(card.get("reference") or "").strip()
    for i, nm in enumerate(names):
        if nm.strip() == ref:
            return i
    for i, nm in enumerate(names):
        if ref and (ref in nm or nm in ref):
            return i
    raise ValueError(f"Could not match reference {ref!r} in candidates {names!r}")


async def main_async(args: argparse.Namespace) -> None:
    require_dev(args.split)
    questions = public_questions(args.split, args.manifest, args.banks)
    refs = dict(read_dev(args.split, args.manifest, args.banks))
    cast_questions = [q for q in questions if q.kind == "cast"]
    if len(cast_questions) != 56:
        raise ValueError(f"Expected 56 Dev cast questions, got {len(cast_questions)}")

    rng = random.Random(args.seed)
    n = len(cast_questions)
    t0 = time.perf_counter()

    masked_images: list[str] = []
    blank_images: list[str] = []
    visible_tiles_list: list[list[int]] = []
    for q in cast_questions:
        m_uri, tiles, _ = cast_mask(q.id, q.image)
        masked_images.append(m_uri)
        blank_images.append(blank_cast_image(q.image))
        visible_tiles_list.append(tiles)

    orig_logprobs: list[list[float]] = []
    orig_targets: list[int] = []
    per_question: list[dict[str, Any]] = []
    orig_correct = shuf_correct = shuf_consistent = blank_correct = swap_correct = 0
    orig_top1_probs: list[float] = []
    shuf_top1_probs: list[float] = []
    blank_top1_probs: list[float] = []
    swap_top1_probs: list[float] = []
    orig_letters: Counter[str] = Counter()
    shuf_letters: Counter[str] = Counter()
    blank_letters: Counter[str] = Counter()
    swap_letters: Counter[str] = Counter()

    with SandboxPool(2) as pool:
        async with VLLMBackend(args.model, args.port) as backend:
            for i, q in enumerate(cast_questions):
                card = refs[q.id]
                names = pp.parse_cast_candidates(q.prompt)
                orig_prompt = pp.build_cast_prompt(q.prompt)
                tgt = _target_index(card, names)

                perm = list(range(len(names)))
                rng.shuffle(perm)
                shuffled_names = [names[idx] for idx in perm]
                shuf_prompt = pp.build_cast_prompt(q.prompt, candidates=shuffled_names)

                s_orig = await backend.score(orig_prompt, CAST_TOKEN_IDS, masked_images[i])
                s_shuf = await backend.score(shuf_prompt, CAST_TOKEN_IDS, masked_images[i])
                s_blank = await backend.score(orig_prompt, CAST_TOKEN_IDS, blank_images[i])
                s_swap = await backend.score(orig_prompt, CAST_TOKEN_IDS, masked_images[(i + 1) % n])

                orig_logprobs.append([float(x) for x in s_orig.logprobs])
                orig_targets.append(tgt)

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

                orig_correct += int(o_g == "correct")
                shuf_correct += int(c1_g == "correct")
                shuf_consistent += int(o_ans == c1_ans)
                blank_correct += int(c2_g == "correct")
                swap_correct += int(c3_g == "correct")

                orig_top1_probs.append(o_p)
                shuf_top1_probs.append(c1_p)
                blank_top1_probs.append(c2_p)
                swap_top1_probs.append(c3_p)

                orig_letters[o_let] += 1
                shuf_letters[c1_let] += 1
                blank_letters[c2_let] += 1
                swap_letters[c3_let] += 1

                per_question.append({
                    "id": q.id,
                    "visible_tiles": visible_tiles_list[i],
                    "target_index": tgt,
                    "original": {
                        "letter": o_let,
                        "answer": o_ans,
                        "top1_prob_t1": round(o_p, 4),
                        "grade": o_g,
                        "logprobs": [round(float(x), 6) for x in s_orig.logprobs],
                    },
                    "control1_option_shuffle": {
                        "perm": perm,
                        "letter": c1_let,
                        "answer": c1_ans,
                        "top1_prob_t1": round(c1_p, 4),
                        "grade": c1_g,
                        "same_character_as_orig": o_ans == c1_ans,
                    },
                    "control2_all_blank": {
                        "letter": c2_let,
                        "answer": c2_ans,
                        "top1_prob_t1": round(c2_p, 4),
                        "grade": c2_g,
                    },
                    "control3_swapped_image": {
                        "swapped_from_id": cast_questions[(i + 1) % n].id,
                        "letter": c3_let,
                        "answer": c3_ans,
                        "top1_prob_t1": round(c3_p, 4),
                        "grade": c3_g,
                    },
                })
                if (i + 1) % 14 == 0 or (i + 1) == n:
                    print(
                        f"[H1 Cast Controls] {i+1}/{n} | orig={orig_correct} shuf={shuf_correct} "
                        f"consist={shuf_consistent} blank={blank_correct} swap={swap_correct}",
                        flush=True,
                    )

    cal_t1 = compute_cal_metrics(orig_logprobs, orig_targets, 1.0)
    cal_tstar = compute_cal_metrics(orig_logprobs, orig_targets, args.cast_temperature)

    orig_acc = orig_correct / n
    blank_acc = blank_correct / n
    swap_acc = swap_correct / n
    gates = {
        "orig_acc_ge_18_56": orig_correct >= 18,
        "all_blank_acc_le_0_25": blank_acc <= 0.25,
        "swapped_image_acc_le_0_25": swap_acc <= 0.25,
    }
    gates["all_pass"] = all(gates.values())

    report = {
        "tag": "h1_v3_s080_cast_controls_dev56",
        "split": "dev",
        "calib_requests": 0,
        "locked_holdout_requests": 0,
        "model": args.model,
        "seed": args.seed,
        "total_questions": n,
        "random_baseline_accuracy": round(1.0 / 9.0, 4),
        "inherited_t_star": args.cast_temperature,
        "t_star_refit": False,
        "conditions": {
            "original_2tile": {
                "correct": orig_correct,
                "accuracy": round(orig_acc, 4),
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
                "accuracy": round(blank_acc, 4),
                "mean_top1_prob": round(statistics.mean(blank_top1_probs), 4),
                "letter_hist": dict(sorted(blank_letters.items())),
            },
            "control3_swapped_wrong_image": {
                "correct": swap_correct,
                "accuracy": round(swap_acc, 4),
                "mean_top1_prob": round(statistics.mean(swap_top1_probs), 4),
                "letter_hist": dict(sorted(swap_letters.items())),
            },
        },
        "calibration_dev56_no_refit": {
            "T_1_0": cal_t1,
            "T_inherited": cal_tstar,
        },
        "gates": gates,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_question": per_question,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("H1 CAST CONTROLS SUMMARY:", json.dumps({k: v for k, v in report.items() if k != "per_question"}, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--model", default="team-model")
    p.add_argument("--port", type=int, default=18084)
    p.add_argument("--manifest", type=Path, default=ROOT / "contracts/split_manifest.json")
    p.add_argument("--banks", type=Path, default=Path("/data/lmfs2026/wzhgjz/final_project/benchmark/banks"))
    p.add_argument("--cast-temperature", type=float, default=INHERITED_T_STAR)
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require_dev(args.split)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
