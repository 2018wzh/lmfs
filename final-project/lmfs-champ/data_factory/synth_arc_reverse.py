"""Reverse-Synthesized Diverse ARC [PROGRAM] + [GRID] Data Factory.

Asks QEngine (qwen4-35b-a3b, enable_thinking=False, concurrency<=2) to synthesize:
  1. A clean standalone `def transform(grid):` Python rule function (no `def first`/`def second`).
  2. A companion `def make_input(rng):` grid generator (dims 3..12, palette 0..9).

Executes both inside an isolated subprocess sandbox on 4-5 distinct inputs
(3-4 train pairs + 1 test pair), enforces anti-degeneracy and AST skeleton dedup,
and emits contract-compliant `[PROGRAM]` (and optional `[GRID]`) JSONL rows.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import (  # noqa: E402
    QEngineClient,
    build_arc_grid_prompt,
    build_arc_program_prompt,
    check_ast_compliance,
    estimate_tokens,
    extract_json_object,
    grid_to_compact,
    has_banned_arc_wrapper,
    is_degenerate_arc_io,
    normalize_ast_skeleton,
    run_isolated_python,
    strip_think_and_fences,
    validate_grid,
)

RULE_FAMILIES: list[tuple[str, str]] = [
    ("object_extraction_bbox", "Find the main non-zero object(s) and extract/crop their bounding box or mask."),
    ("gravity_slide", "Apply gravity or slide colored cells down/up/left/right until hitting boundary or obstacle."),
    ("color_mapping_swap", "Remap or swap colors based on a clear structural rule (frequency, neighbor count, row parity, or legend)."),
    ("tiling_repeat", "Tile, repeat, or stamp a pattern/subgrid with optional flips or color shifts."),
    ("symmetry_mirror_complete", "Reflect, rotate, or complete a symmetric pattern along horizontal, vertical, or diagonal axes."),
    ("hollow_fill_border", "Draw borders around objects, hollow out interiors, or flood-fill enclosed background regions."),
    ("row_col_sort_filter", "Reorder, sort, reverse, deduplicate, or filter rows/columns by non-zero count or key color."),
    ("diagonal_pattern_draw", "Connect anchor pixels or draw lines/crosses/diagonals/checkers using a deterministic rule."),
    ("scaling_downsampling", "Upscale each cell into kxk blocks or downsample blocks by majority/non-zero/priority color."),
    ("counting_to_color", "Count distinct objects, non-zero cells, or color frequencies and encode the count as a colored bar or recolor."),
    ("connected_component_recolor", "Label 4-connected components and recolor them by area rank, bounding box shape, or position."),
    ("mask_overlay", "Split the grid by a divider line or color layer and overlay/XOR/combine the two halves."),
]

_SYSTEM_PROMPT = (
    "You are an expert ARC-AGI task designer. "
    "Respond ONLY with a single valid JSON object. No markdown explanation outside JSON."
)

_USER_TEMPLATE = """Design ONE novel, crisp, deterministic ARC-style grid transformation task in the family:
Family: {family}
Idea hint: {hint}

Variation seed: {seed_tag}

Requirements:
1. `transform_code`: a clean, standalone Python source defining `def transform(grid):`.
   - Input `grid` is a rectangular 2D list of ints (0..9), dimensions between 3x3 and 12x12.
   - Return a NEW rectangular 2D list of ints (0..9), non-empty, dimensions 1..15 (prefer 3..12).
   - Do NOT mutate the input grid in place.
   - Do NOT use `def first` or `def second` nested wrappers. Keep code clean, readable, and idiomatic.
   - Only use pure Python builtins or explicit imports from: math, collections, itertools, functools, copy, operator.
   - Avoid private attributes (`_foo` on objects) and avoid `random` inside `transform(grid)`.
2. `make_input_code`: a clean Python source defining `def make_input(rng):`.
   - `rng` is a `random.Random` instance.
   - Returns a rectangular 2D list of ints (0..9), dimensions between 3x3 and 12x12.
   - Each call with a different seed should produce a distinct, valid input where `transform(grid) != grid` and the output has at least 2 distinct colors.
   - The rule MUST be inferable from 3-4 input/output examples.
3. Return ONLY a JSON object with exact keys:
   {{"family": "{family}", "description": "short English rule summary", "transform_code": "...", "make_input_code": "..."}}"""

_ARC_SANDBOX_WORKER = r'''
import builtins
import json
import random
import sys
import copy

ALLOWED = {
    "math", "collections", "itertools", "functools", "operator", "copy",
    "heapq", "bisect", "typing", "random", "numbers",
}
modules = {name: __import__(name) for name in sorted(ALLOWED)}

def _load(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in modules or any(n.startswith("_") or n == "*" for n in fromlist or ()):
        raise ImportError("disallowed import: " + str(name))
    return modules[name]

safe = {k: v for k, v in vars(builtins).items() if k not in {
    "open", "eval", "exec", "compile", "input", "breakpoint", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "help", "exit", "quit", "__loader__", "__spec__"
}}
safe["__import__"] = _load

def main():
    req = json.loads(sys.stdin.read())
    t_code = req["transform_code"]
    m_code = req["make_input_code"]
    seed = int(req["seed"])
    n_pairs = int(req["n_pairs"])

    env_t = {"__name__": "arc_t", "__builtins__": safe.copy()}
    env_m = {"__name__": "arc_m", "__builtins__": safe.copy()}
    exec(compile(t_code, "transform.py", "exec"), env_t)
    exec(compile(m_code, "make_input.py", "exec"), env_m)

    if "transform" not in env_t or not callable(env_t["transform"]):
        print(json.dumps({"status": "failed", "error": "missing_transform"}))
        return
    if "make_input" not in env_m or not callable(env_m["make_input"]):
        print(json.dumps({"status": "failed", "error": "missing_make_input"}))
        return

    rng = random.Random(seed)
    pairs = []
    seen_inps = set()
    attempts = 0
    while len(pairs) < n_pairs and attempts < n_pairs * 8:
        attempts += 1
        inp = env_m["make_input"](rng)
        if not isinstance(inp, list) or not (3 <= len(inp) <= 12):
            continue
        if not isinstance(inp[0], list) or not (3 <= len(inp[0]) <= 12):
            continue
        w = len(inp[0])
        if any(not isinstance(r, list) or len(r) != w or any(type(c) is not int or not (0 <= c <= 9) for c in r) for r in inp):
            continue
        key = json.dumps(inp, separators=(",", ":"))
        if key in seen_inps:
            continue
        seen_inps.add(key)
        inp_copy = copy.deepcopy(inp)
        out = env_t["transform"](inp_copy)
        if inp_copy != inp:
            print(json.dumps({"status": "failed", "error": "transform_mutated_input"}))
            return
        if not isinstance(out, list) or not (1 <= len(out) <= 15):
            continue
        if not isinstance(out[0], list) or not (1 <= len(out[0]) <= 15):
            continue
        ow = len(out[0])
        if any(not isinstance(r, list) or len(r) != ow or any(type(c) is not int or not (0 <= c <= 9) for c in r) for r in out):
            continue
        pairs.append([inp, out])

    if len(pairs) < n_pairs:
        print(json.dumps({"status": "failed", "error": f"only_got_{len(pairs)}_valid_pairs"}))
        return
    print(json.dumps({"status": "done", "pairs": pairs}))

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}))
'''


def _clean_transform_source(raw_code: str) -> str:
    code = strip_think_and_fences(raw_code).strip()
    if "```" in code:
        raise ValueError("markdown_fence_present")
    if "<think>" in code or "</think>" in code:
        raise ValueError("think_tag_present")
    return code


def validate_arc_candidate(
    transform_code: str,
    make_input_code: str,
    *,
    seed: int,
    n_pairs: int = 4,
    seen_skeletons: set[str] | None = None,
    timeout_s: float = 2.5,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate syntax, bans, AST uniqueness, and isolated sandbox execution."""
    try:
        t_code = _clean_transform_source(transform_code)
        m_code = _clean_transform_source(make_input_code)
    except ValueError as exc:
        return None, str(exc)

    ban = has_banned_arc_wrapper(t_code)
    if ban:
        return None, ban

    ast_err = check_ast_compliance(t_code)
    if ast_err:
        return None, f"transform_ast:{ast_err}"
    m_ast_err = check_ast_compliance(m_code)
    if m_ast_err:
        return None, f"make_input_ast:{m_ast_err}"

    try:
        tree = ast.parse(t_code)
    except SyntaxError as exc:
        return None, f"transform_syntax:{exc}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "transform" for n in tree.body):
        return None, "missing_top_level_transform"

    _, skel_hash = normalize_ast_skeleton(t_code)
    if seen_skeletons is not None and skel_hash in seen_skeletons:
        return None, "duplicate_ast_skeleton"

    res = run_isolated_python(
        {
            "transform_code": t_code,
            "make_input_code": m_code,
            "seed": seed,
            "n_pairs": n_pairs,
        },
        _ARC_SANDBOX_WORKER,
        timeout_s=timeout_s,
    )
    if res.get("status") != "done":
        return None, f"sandbox:{res.get('error', res.get('status'))}"

    pairs: list[tuple[list[list[int]], list[list[int]]]] = [(p[0], p[1]) for p in res["pairs"]]
    degen = is_degenerate_arc_io(pairs)
    if degen:
        return None, degen

    for inp, out in pairs:
        if not validate_grid(inp, 3, 12) or not validate_grid(out, 1, 15):
            return None, "invalid_grid_dimensions"

    return {
        "transform_code": t_code,
        "make_input_code": m_code,
        "skeleton_hash": skel_hash,
        "train_pairs": pairs[:-1],
        "test_pair": pairs[-1],
    }, None


def build_raw_arc_prompt(
    train_pairs: list[tuple[list[list[int]], list[list[int]]]],
    test_input: list[list[int]],
) -> str:
    lines = [
        "以下是几个输入输出示例，每个网格是 JSON 二维数字矩阵（0-9）。"
        "请推断变换规律，只返回测试输入对应的 JSON 二维数字矩阵。",
        "",
    ]
    for i, (inp, out) in enumerate(train_pairs, 1):
        lines.append(f"示例 {i}：")
        lines.append("输入：" + json.dumps(inp, separators=(", ", ": ")))
        lines.append("输出：" + json.dumps(out, separators=(", ", ": ")))
        lines.append("")
    lines.append("测试输入：")
    lines.append(json.dumps(test_input, separators=(", ", ": ")))
    return "\n".join(lines)


def make_arc_records(
    validated: dict[str, Any],
    *,
    sample_id: str,
    family: str,
    description: str,
    emit_grid: bool = False,
    max_tokens: int = 3500,
) -> tuple[list[dict[str, Any]], str | None]:
    raw_prompt = build_raw_arc_prompt(validated["train_pairs"], validated["test_pair"][0])
    prog_prompt = build_arc_program_prompt(raw_prompt)
    prog_target = validated["transform_code"]

    est = estimate_tokens(prog_prompt + "\n" + prog_target)
    if est > max_tokens:
        return [], f"too_many_tokens:{est}"

    meta = {
        "source": "w8_reverse_arc",
        "family": family,
        "description": description,
        "ast_skeleton": validated["skeleton_hash"],
        "n_train_pairs": len(validated["train_pairs"]),
        "test_shape": [len(validated["test_pair"][0]), len(validated["test_pair"][0][0])],
        "out_shape": [len(validated["test_pair"][1]), len(validated["test_pair"][1][0])],
        "est_tokens": est,
    }
    records = [
        {
            "id": sample_id,
            "kind": "arc",
            "prefix": "[PROGRAM]",
            "image": "",
            "prompt": prog_prompt,
            "target": prog_target,
            "meta": meta,
        }
    ]
    if emit_grid:
        grid_prompt = build_arc_grid_prompt(raw_prompt)
        grid_target = grid_to_compact(validated["test_pair"][1])
        g_est = estimate_tokens(grid_prompt + "\n" + grid_target)
        if g_est <= max_tokens:
            records.append(
                {
                    "id": f"{sample_id}_grid",
                    "kind": "arc",
                    "prefix": "[GRID]",
                    "image": "",
                    "prompt": grid_prompt,
                    "target": grid_target,
                    "meta": {**meta, "pair_type": "grid", "est_tokens": g_est},
                }
            )
    return records, None


async def run_factory(
    *,
    target_count: int,
    max_attempts: int,
    base_url: str,
    model: str,
    concurrency: int,
    emit_grid: bool,
    output_path: Path,
    stats_path: Path | None,
    seed: int,
    n_pairs: int,
    max_tokens: int,
) -> dict[str, Any]:
    client = QEngineClient(base_url=base_url, model=model, concurrency=concurrency)
    rng = random.Random(seed)
    seen_skeletons: set[str] = set()
    accepted_records: list[dict[str, Any]] = []
    reject_reasons: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    attempts = 0
    accepted_tasks = 0
    t0 = time.perf_counter()

    lock = asyncio.Lock()

    async def worker(worker_idx: int) -> None:
        nonlocal attempts, accepted_tasks
        while True:
            async with lock:
                if accepted_tasks >= target_count or attempts >= max_attempts:
                    return
                idx = attempts
                attempts += 1
                family, hint = RULE_FAMILIES[idx % len(RULE_FAMILIES)]
                local_seed = rng.randint(1, 10_000_000)

            user_prompt = _USER_TEMPLATE.format(
                family=family,
                hint=hint,
                seed_tag=f"w{worker_idx}-i{idx}-s{local_seed}",
            )
            try:
                raw = await client.complete(
                    _SYSTEM_PROMPT,
                    user_prompt,
                    temperature=0.8,
                    max_tokens=1500,
                )
                obj = extract_json_object(raw)
                t_code = str(obj.get("transform_code", ""))
                m_code = str(obj.get("make_input_code", ""))
                desc = str(obj.get("description", "")).strip()
            except Exception as exc:
                async with lock:
                    reject_reasons[f"llm_or_json:{type(exc).__name__}"] += 1
                continue

            validated, err = await asyncio.to_thread(
                validate_arc_candidate,
                t_code,
                m_code,
                seed=local_seed,
                n_pairs=n_pairs,
                seen_skeletons=None,
            )
            if err or validated is None:
                async with lock:
                    reject_reasons[str(err).split(":", 1)[0]] += 1
                continue

            async with lock:
                if accepted_tasks >= target_count:
                    return
                if validated["skeleton_hash"] in seen_skeletons:
                    reject_reasons["duplicate_ast_skeleton"] += 1
                    continue
                sample_id = f"w8_arc_{accepted_tasks:05d}"
                recs, rec_err = make_arc_records(
                    validated,
                    sample_id=sample_id,
                    family=family,
                    description=desc,
                    emit_grid=emit_grid,
                    max_tokens=max_tokens,
                )
                if rec_err or not recs:
                    reject_reasons[str(rec_err).split(":", 1)[0]] += 1
                    continue
                seen_skeletons.add(validated["skeleton_hash"])
                accepted_records.extend(recs)
                accepted_tasks += 1
                family_counts[family] += 1
                print(
                    f"[ARC] accepted={accepted_tasks}/{target_count} "
                    f"attempts={attempts} family={family} rows={len(accepted_records)}",
                    flush=True,
                )

    workers = [asyncio.create_task(worker(i)) for i in range(client.concurrency)]
    await asyncio.gather(*workers)

    elapsed_s = time.perf_counter() - t0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in accepted_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "factory": "synth_arc_reverse",
        "target_tasks": target_count,
        "accepted_tasks": accepted_tasks,
        "emitted_rows": len(accepted_records),
        "attempts": attempts,
        "yield_rate": round(accepted_tasks / max(1, attempts), 4),
        "unique_ast_skeletons": len(seen_skeletons),
        "elapsed_s": round(elapsed_s, 2),
        "tasks_per_min": round(accepted_tasks / max(elapsed_s / 60.0, 1e-6), 2),
        "rows_per_min": round(len(accepted_records) / max(elapsed_s / 60.0, 1e-6), 2),
        "concurrency": client.concurrency,
        "model": model,
        "family_counts": dict(family_counts),
        "reject_reasons": dict(reject_reasons),
        "output": str(output_path),
    }
    if stats_path:
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Reverse-synthesized diverse ARC data factory")
    ap.add_argument("--target-count", type=int, default=20)
    ap.add_argument("--max-attempts", type=int, default=0, help="0 => target_count * 6")
    ap.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--emit-grid", action="store_true")
    ap.add_argument("--n-pairs", type=int, default=4, help="Total pairs (n-1 train + 1 test)")
    ap.add_argument("--max-tokens", type=int, default=3500)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stats-out", type=Path, default=None)
    args = ap.parse_args()

    max_attempts = args.max_attempts if args.max_attempts > 0 else args.target_count * 6
    stats = asyncio.run(
        run_factory(
            target_count=args.target_count,
            max_attempts=max_attempts,
            base_url=args.base_url,
            model=args.model,
            concurrency=args.concurrency,
            emit_grid=args.emit_grid,
            output_path=args.output,
            stats_path=args.stats_out,
            seed=args.seed,
            n_pairs=max(4, min(args.n_pairs, 5)),
            max_tokens=args.max_tokens,
        )
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0 if stats["accepted_tasks"] >= args.target_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
