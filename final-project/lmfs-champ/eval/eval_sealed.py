"""Sealed one-shot evaluator for Calib 12 and Locked Holdout 12.

Strict discipline:
- Never modifies eval/eval_dev.py's require_dev guard.
- Requires explicit --confirm-one-shot flag.
- Refuses to overwrite an existing --out directory.
- Reuses eval_dev.Solver (with use_w7c_guards=True by default), grading, and vLLM launcher.
- Exports strictly 2-tile Cast calibration records (no full-image control mixed in).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contracts import prompt_protocol as pp
from contracts.build_split_manifest import read_cards
from eval import eval_dev as ed
from harness.calibration import _metrics, _nll, apply_temperature, fit_temperature
from harness.sandbox import SandboxPool
from serving.backend import VLLMBackend
from serving.launch_vllm import MODEL, TEMPLATE, Server, command, gpu_mib

VALID_SEALED_SPLITS = ("calib", "locked_holdout")


def require_sealed_split(split: str) -> str:
    if split not in VALID_SEALED_SPLITS:
        raise ValueError(f"Expected sealed split in {VALID_SEALED_SPLITS}, got {split!r}")
    return split


def ensure_one_shot(split: str, confirm_one_shot: bool, out_dir: Path) -> None:
    require_sealed_split(split)
    if not confirm_one_shot:
        raise ValueError(
            f"Refusing to evaluate sealed split {split!r} without explicit --confirm-one-shot flag."
        )
    if out_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing sealed output directory: {out_dir}"
        )


def read_sealed(split: str, manifest_path: Path, banks: Path):
    """Yield (question_id, card) for the requested sealed split with integrity checks."""
    require_sealed_split(split)
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    splits = manifest["splits"]
    ids = list(splits[split])
    other_splits = [k for k in ("dev", "calib", "locked_holdout") if k != split]
    other_ids = set().union(*(set(splits[k]) for k in other_splits))
    if len(ids) != 12 or len(set(ids)) != 12 or (set(ids) & other_ids):
        raise ValueError(f"Invalid {split} membership: len={len(ids)}, unique={len(set(ids))}")
    if manifest["seed"] != 20261221:
        raise ValueError("Unexpected split seed")
    if any(not re.fullmatch(r"\d{2}", i) for i in ids):
        raise ValueError("Invalid bank ID")
    for bank in ids:
        cards = read_cards(banks / bank / "cards.json", manifest["remote_bank_sha256"][bank])
        if Counter(c["kind"] for c in cards) != dict.fromkeys(pp.VALID_KINDS, 2):
            raise ValueError(f"Invalid {split} bank composition for bank {bank}")
        for pos, card in enumerate(cards, 1):
            yield f"bank-{bank}-{pos:02d}", card


def public_sealed_questions(split: str, manifest_path: Path, banks: Path) -> list[ed.PublicQuestion]:
    return [
        ed.PublicQuestion(i, c["kind"], c["prompt"], c["image"] or None)
        for i, c in read_sealed(split, manifest_path, banks)
    ]


def brier_score(probs_list: list[list[float]], targets: list[int]) -> float:
    """Multi-class Brier score: mean sum_k (p_k - y_k)^2."""
    if not probs_list or len(probs_list) != len(targets):
        raise ValueError("probs_list and targets must be non-empty and of equal length")
    total = 0.0
    for probs, y in zip(probs_list, targets):
        for i, p in enumerate(probs):
            diff = p - (1.0 if i == y else 0.0)
            total += diff * diff
    return total / len(targets)


def resolve_cast_target_index(candidate_names: list[str], reference: str) -> int:
    """Derive gold target index (0..8) offline from reference matching candidate_names."""
    gold_aliases = ed.aliases("cast", reference)
    matches = [idx for idx, name in enumerate(candidate_names) if ed.norm(name) in gold_aliases]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        # Rare alias collision: prefer exact first-line match.
        first_line = ed.norm(reference.partition("\n")[0].split("（", 1)[0])
        exact = [idx for idx in matches if ed.norm(candidate_names[idx]) == first_line]
        if exact:
            return exact[0]
        return matches[0]
    raise ValueError(
        f"No candidate in {candidate_names!r} matched gold cast aliases {sorted(gold_aliases)!r}"
    )


def extract_cast_calibration_records(
    details: list[dict[str, Any]],
    refs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract standard 2-tile Cast calibration records (no full-image control mixed in)."""
    records: list[dict[str, Any]] = []
    for row in details:
        if row["kind"] != "cast":
            continue
        qid = row["id"]
        card = refs[qid]
        diag = row.get("diagnostics") or {}
        choice_scores = diag.get("choice_scores")
        if not choice_scores:
            raise ValueError(f"Missing two_tiles choice_scores for cast question {qid}")
        candidate_names = pp.parse_cast_candidates(card["prompt"])
        if len(candidate_names) != 9:
            raise ValueError(f"Expected 9 cast candidates for {qid}, got {len(candidate_names)}")
        token_ids = list(choice_scores["token_ids"])
        logprobs = [float(x) for x in choice_scores["logprobs"]]
        if len(token_ids) != 9 or len(logprobs) != 9:
            raise ValueError(f"Expected 9 token_ids/logprobs for {qid}")
        visible_tiles = list(diag.get("visible_tiles") or [])
        if len(visible_tiles) != 2:
            raise ValueError(f"Expected 2 visible_tiles for {qid}, got {visible_tiles}")
        image_sha256 = str(diag.get("masked_image_sha256") or "")
        target_index = resolve_cast_target_index(candidate_names, card["reference"])
        records.append({
            "id": qid,
            "candidate_names": candidate_names,
            "token_ids": token_ids,
            "logprobs": logprobs,
            "target_index": target_index,
            "visible_tiles": visible_tiles,
            "image_sha256": image_sha256,
        })
    return records


def evaluate_cast_temperature(
    records: list[dict[str, Any]],
    temperature: float,
) -> dict[str, Any]:
    """Evaluate raw (T=1.0) vs calibrated (T=temperature) metrics on Cast records."""
    logits_list = [r["logprobs"] for r in records]
    targets = [int(r["target_index"]) for r in records]
    probs_raw = [apply_temperature(z, 1.0) for z in logits_list]
    probs_cal = [apply_temperature(z, temperature) for z in logits_list]
    m_raw = _metrics(probs_raw, targets)
    m_cal = _metrics(probs_cal, targets)
    top1_matches = sum(
        max(range(len(pr)), key=lambda i: pr[i]) == max(range(len(pc)), key=lambda i: pc[i])
        for pr, pc in zip(probs_raw, probs_cal)
    )
    return {
        "temperature": float(temperature),
        "n_samples": len(targets),
        "top1_match_rate": top1_matches / len(targets),
        "accuracy": m_cal["accuracy"],
        "nll_raw": _nll(logits_list, targets, 1.0),
        "nll_calibrated": _nll(logits_list, targets, temperature),
        "brier_raw": brier_score(probs_raw, targets),
        "brier_calibrated": brier_score(probs_cal, targets),
        "ece_raw": m_raw["ece"],
        "ece_calibrated": m_cal["ece"],
        "mean_top1_prob_raw": m_raw["mean_top1_prob"],
        "mean_top1_prob_calibrated": m_cal["mean_top1_prob"],
        "hiconf_08_err_raw": m_raw["hiconf_08_err"],
        "hiconf_08_err_calibrated": m_cal["hiconf_08_err"],
    }


def fit_and_summarize_cast_temperature(
    records: list[dict[str, Any]],
    input_sha256: str,
    split: str,
    t_min: float = 0.25,
    t_max: float = 10.0,
) -> dict[str, Any]:
    """Fit global scalar T* on 2-tile Cast records and report NLL/Brier/ECE."""
    logits_list = [r["logprobs"] for r in records]
    targets = [int(r["target_index"]) for r in records]
    fit = fit_temperature(logits_list, targets, t_min=t_min, t_max=t_max)
    t_star = float(fit["temperature"])
    probs_before = [apply_temperature(z, 1.0) for z in logits_list]
    probs_after = [apply_temperature(z, t_star) for z in logits_list]
    top1_matches = sum(
        max(range(len(pb)), key=lambda i: pb[i]) == max(range(len(pa)), key=lambda i: pa[i])
        for pb, pa in zip(probs_before, probs_after)
    )
    top1_match_rate = top1_matches / len(targets)
    if top1_match_rate != 1.0:
        raise RuntimeError(f"Temperature scaling violated argmax preservation: {top1_match_rate}")
    return {
        "split": split,
        "temperature": t_star,
        "t_min": t_min,
        "t_max": t_max,
        "n_samples": len(targets),
        "nll_before": fit["nll_before"],
        "nll_after": fit["nll_after"],
        "brier_before": brier_score(probs_before, targets),
        "brier_after": brier_score(probs_after, targets),
        "ece_before": fit["ece_before"],
        "ece_after": fit["ece_after"],
        "accuracy": fit["accuracy"],
        "top1_match_rate": top1_match_rate,
        "mean_top1_prob_before": fit["mean_top1_prob_before"],
        "mean_top1_prob_after": fit["mean_top1_prob_after"],
        "hiconf_08_err_before": fit["hiconf_08_err_before"],
        "hiconf_08_err_after": fit["hiconf_08_err_after"],
        "input_sha256": input_sha256,
    }


def compute_harness_sha256() -> str:
    paths: list[Path] = []
    for folder in ("contracts", "serving", "harness"):
        d = ROOT / folder
        if d.exists():
            for p in sorted(d.glob("*")):
                if p.is_file() and p.suffix in (".py", ".jinja"):
                    paths.append(p)
    mapping = {str(p.relative_to(ROOT)).replace("\\", "/"): ed.digest(p) for p in paths}
    return hashlib.sha256(json.dumps(mapping, sort_keys=True).encode("utf-8")).hexdigest()


async def run(args: argparse.Namespace) -> None:
    ensure_one_shot(args.split, args.confirm_one_shot, args.out)
    questions = public_sealed_questions(args.split, args.manifest, args.banks)
    expected_total = 192
    if len(questions) != expected_total or len({q.id for q in questions}) != expected_total:
        raise ValueError(f"{args.split} must contain {expected_total} unique questions, got {len(questions)}")

    args.out.mkdir(parents=True, exist_ok=False)
    from transformers import AutoProcessor, AutoTokenizer
    import importlib.metadata as metadata

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Path(args.model)
    files = [p for p in model.iterdir() if p.is_file()]
    model_sha256 = ed.hash_files(files)
    harness_sha256 = compute_harness_sha256()
    manifest_sha256 = ed.digest(args.manifest)

    server_log = args.out / f"{args.split}_vllm_server.log"
    run_info: dict[str, Any] = {
        "split": args.split,
        "one_shot": True,
        "cast_source_audit": ed.inspect_cast_sources(questions),
        "max_model_len": args.max_model_len,
        "model": str(args.model),
        "model_sha256": model_sha256,
        "harness_sha256": harness_sha256,
        "manifest_sha256": manifest_sha256,
        "tokenizer_hash": ed.hash_files([p for p in files if "tokenizer" in p.name or p.name in ("vocab.json", "merges.txt")]),
        "processor_hash": ed.hash_files([p for p in files if "processor" in p.name or "preprocessor" in p.name]),
        "prompt_protocol_version": ed.digest(ROOT / "contracts/prompt_protocol.py"),
        "chat_template_hash": ed.digest(TEMPLATE),
        "vllm_version": metadata.version("vllm"),
        "dtype": "bfloat16",
        "engine_config_hash": hashlib.sha256(json.dumps(command(args.port, args.model, args.max_model_len)).encode()).hexdigest(),
        "engine_command": command(args.port, args.model, args.max_model_len),
        "initial_gpu_mib": gpu_mib(),
        "concurrency": args.concurrency,
        "use_w7c_guards": bool(args.use_w7c_guards),
        "fit_temperature": bool(args.fit_temperature),
        "cast_temperature_input": float(args.cast_temperature) if args.cast_temperature is not None else None,
        "calib_requests": 0,
        "locked_holdout_requests": 0,
    }

    started = time.perf_counter()
    with SandboxPool(4) as pool:
        async with Server(args.port, server_log, args.model, args.max_model_len) as server:
            async with VLLMBackend(args.model, args.port, tokenizer=tokenizer) as backend:
                run_info["startup_s"] = server.startup_s
                run_info["warmup_ms"] = await backend.warmup()
                run_info["steady_gpu_mib"] = gpu_mib()
                gpu_samples = [run_info["steady_gpu_mib"]]

                async def sample_gpu() -> None:
                    while True:
                        gpu_samples.append(await asyncio.to_thread(gpu_mib))
                        await asyncio.sleep(0.5)

                sampler = asyncio.create_task(sample_gpu())
                run_info["pre_eval_requests"] = backend.request_count
                solver = ed.Solver(
                    backend,
                    pool,
                    processor,
                    args.max_model_len,
                    use_w7c_guards=bool(args.use_w7c_guards),
                )
                submissions = []
                semaphore = asyncio.Semaphore(args.concurrency)

                async def one(q: ed.PublicQuestion):
                    async with semaphore:
                        return await solver.solve(q)

                pending_path = args.out / f"{args.split}_pending_submissions.jsonl"
                with pending_path.open("w", encoding="utf8") as pending:
                    for offset in range(0, len(questions), args.concurrency):
                        batch = await asyncio.gather(*(one(q) for q in questions[offset:offset + args.concurrency]))
                        submissions.extend(batch)
                        for sub in batch:
                            pending.write(json.dumps(asdict(sub), ensure_ascii=False) + "\n")
                        pending.flush()
                        print(f"{args.split} submitted {len(submissions)}/{expected_total}", flush=True)

                model_requests = backend.request_count - run_info["pre_eval_requests"]
                if args.split == "calib":
                    run_info["calib_requests"] = model_requests
                else:
                    run_info["locked_holdout_requests"] = model_requests

                sampler.cancel()
                try:
                    await sampler
                except asyncio.CancelledError:
                    pass
                run_info["peak_observed_gpu_mib"] = max(gpu_samples)
                run_info["gpu_sample_count"] = len(gpu_samples)

        run_info["final_gpu_mib"] = gpu_mib()
        run_info["inference_seconds"] = time.perf_counter() - started

        # Offline grading strictly AFTER inference is complete and vLLM is shut down.
        refs = dict(read_sealed(args.split, args.manifest, args.banks))
        details = []
        for sub in submissions:
            card = refs[sub.id]
            fast_grade, fast_reason = ed.grade(card, sub.fast, pool)
            final_grade, final_reason = (
                (fast_grade, fast_reason) if sub.fast == sub.final else ed.grade(card, sub.final, pool)
            )
            if final_grade == "review":
                sub.tag(ed.ERROR_TAGS.NEEDS_REVIEW)
            if final_grade == "wrong":
                sub.tag(ed.ERROR_TAGS.WRONG_CHOICE if sub.kind == "cast" else ed.ERROR_TAGS.WRONG_ANSWER)
            if final_reason == "matrix_format":
                sub.tag(ed.ERROR_TAGS.GRID_SHAPE_ERROR)
            if sub.kind == "code" and final_grade == "wrong":
                sub.tag(ed.ERROR_TAGS.TEST_FAILURE)
            if fast_grade == "correct" and final_grade != "correct":
                sub.tag(ed.ERROR_TAGS.VERIFIER_REGRESSION)
            row = asdict(sub) | {
                "fast_grade": fast_grade,
                "fast_reason": fast_reason,
                "final_grade": final_grade,
                "final_reason": final_reason,
            }
            if sub.kind == "cast" and "cast_full_image_control" in sub.diagnostics:
                control = row["diagnostics"]["cast_full_image_control"]
                control["grade"], control["reason"] = ed.grade(card, control["answer"], pool)
            if sub.kind == "object":
                row["object_top5_correct"] = any(
                    ed.norm(x) in ed.aliases("object", card["reference"])
                    for x in sub.diagnostics.get("top_candidates", [])
                )
            details.append(row)

    if len(details) != expected_total or len({x["id"] for x in details}) != expected_total:
        raise ValueError("Incomplete sealed submissions")

    # Export strictly 2-tile Cast calibration records.
    cast_records = extract_cast_calibration_records(details, refs)
    cast_records_path = args.out / "cast_calibration_records.json"
    cast_records_text = json.dumps(cast_records, ensure_ascii=False, indent=2) + "\n"
    cast_records_path.write_text(cast_records_text, encoding="utf8")
    cast_records_sha256 = hashlib.sha256(cast_records_text.encode("utf8")).hexdigest()

    calibration_result = None
    if args.fit_temperature:
        calibration_result = fit_and_summarize_cast_temperature(
            cast_records,
            input_sha256=cast_records_sha256,
            split=args.split,
            t_min=0.25,
            t_max=10.0,
        )
        (args.out / "calibration_result.json").write_text(
            json.dumps(calibration_result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf8",
        )

    cast_eval_report = None
    if args.cast_temperature is not None:
        cast_eval_report = evaluate_cast_temperature(cast_records, args.cast_temperature)
        cast_eval_report["split"] = args.split
        cast_eval_report["input_sha256"] = cast_records_sha256
        (args.out / "cast_calibration_eval.json").write_text(
            json.dumps(cast_eval_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf8",
        )

    by_kind: dict[str, Any] = {}
    for kind in pp.VALID_KINDS:
        rows = [x for x in details if x["kind"] == kind]
        f = sum(x["fast_grade"] == "correct" for x in rows)
        z = sum(x["final_grade"] == "correct" for x in rows)
        rescued = sum(x["fast_grade"] != "correct" and x["final_grade"] == "correct" for x in rows)
        regressed = sum(x["fast_grade"] == "correct" and x["final_grade"] != "correct" for x in rows)
        by_kind[kind] = {
            "count": len(rows),
            "fast_correct": f,
            "final_correct": z,
            "rescued": rescued,
            "regressed": regressed,
            "review": sum(x["final_grade"] == "review" for x in rows),
            "fast_points": f * ed.WEIGHTS.get(kind, 0) / len(rows),
            "final_points": z * ed.WEIGHTS.get(kind, 0) / len(rows),
            "fast_p50_ms": statistics.median(x["fast_ms"] for x in rows),
            "fast_p95_ms": ed.percentile([x["fast_ms"] for x in rows], 0.95),
            "final_p50_ms": statistics.median(x["final_ms"] for x in rows),
            "final_p95_ms": ed.percentile([x["final_ms"] for x in rows], 0.95),
        }

    fast_score = sum(v["fast_points"] for v in by_kind.values())
    final_score = sum(v["final_points"] for v in by_kind.values())
    rows7 = [x for x in details if x["kind"] != "object"]
    indep_total = len(rows7)
    object_total = expected_total - indep_total
    http_400_count = server_log.read_text(errors="replace").count("400 Bad Request")
    backend_error_count = sum(ed.ERROR_TAGS.BACKEND_ERROR.value in x["error_tags"] for x in details)

    summary: dict[str, Any] = {
        "split": args.split,
        "one_shot": True,
        "model_sha256": model_sha256,
        "harness_sha256": harness_sha256,
        "manifest_sha256": manifest_sha256,
        "unique_ids": sorted(x["id"] for x in details),
        "total": expected_total,
        "independent_total": indep_total,
        "object_total": object_total,
        "calib_requests": run_info["calib_requests"],
        "locked_holdout_requests": run_info["locked_holdout_requests"],
        "by_kind": by_kind,
        "fast_points": fast_score,
        "final_points": final_score,
        "points_max": 160,
        "harness_weighted_net": final_score - fast_score,
        "rescued": sum(v["rescued"] for k, v in by_kind.items() if k != "object"),
        "regressed": sum(v["regressed"] for k, v in by_kind.items() if k != "object"),
        "fast_accuracy": sum(x["fast_grade"] == "correct" for x in rows7) / indep_total,
        "final_accuracy": sum(x["final_grade"] == "correct" for x in rows7) / indep_total,
        "object_top5_correct": sum(x.get("object_top5_correct", False) for x in details),
        "fast_p50_ms": statistics.median(x["fast_ms"] for x in details),
        "fast_p95_ms": ed.percentile([x["fast_ms"] for x in details], 0.95),
        "final_p50_ms": statistics.median(x["final_ms"] for x in details),
        "final_p95_ms": ed.percentile([x["final_ms"] for x in details], 0.95),
        "error_tag_counts": dict(Counter(tag for x in details for tag in x["error_tags"])),
        "changed": sum(x["fast"] != x["final"] for x in details),
        "review": sum(x["final_grade"] == "review" for x in details),
        "http_400_count": http_400_count,
        "backend_error_count": backend_error_count,
        "cast_calibration_records_count": len(cast_records),
        "cast_calibration_records_sha256": cast_records_sha256,
        "cast_full_image_control": {
            "count": sum("cast_full_image_control" in x["diagnostics"] for x in details),
            "correct": sum(
                x["diagnostics"].get("cast_full_image_control", {}).get("grade") == "correct"
                for x in details
            ),
        },
        "code_fast_ast_valid": sum(
            not x["diagnostics"].get("fast_ast_error", "missing")
            for x in details
            if x["kind"] == "code"
        ),
    }
    if calibration_result is not None:
        summary["calibration_result"] = calibration_result
    if cast_eval_report is not None:
        summary["cast_calibration_eval"] = cast_eval_report

    run_info["total_seconds"] = time.perf_counter() - started
    errors = [
        x for x in details
        if x["final_grade"] != "correct" or x["fast_grade"] != "correct" or x["fast"] != x["final"] or x["error_tags"]
    ]
    for name, obj in [("run", run_info), ("summary", summary), ("errors", errors)]:
        (args.out / f"{args.split}_{name}.json").write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
            encoding="utf8",
        )
    (args.out / f"{args.split}_details.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in details),
        encoding="utf8",
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "unique_ids"}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot sealed split evaluator (Calib 12 / Locked Holdout 12).")
    parser.add_argument("--split", required=True, choices=VALID_SEALED_SPLITS)
    parser.add_argument("--confirm-one-shot", action="store_true", default=False)
    parser.add_argument("--manifest", type=Path, default=ROOT / "contracts/split_manifest.json")
    parser.add_argument("--banks", type=Path, default=ROOT / "benchmark/banks")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--port", type=int, default=18084)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--use-w7c-guards", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fit-temperature", action="store_true", default=False)
    parser.add_argument("--cast-temperature", type=float, default=None)
    args = parser.parse_args()
    if args.concurrency < 1:
        raise ValueError("concurrency must be positive")
    ensure_one_shot(args.split, args.confirm_one_shot, args.out)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
