"""V4 Zero-Leakage Reverse-Synthesized ARC Data Factory.

Supports:
- configurable concurrency (e.g. MAX_WORKERS=4 for pure text on RTX3090x2)
- enable_thinking toggle (for pilot comparison)
- bank52 zero-leakage filtering (arc_grids + exact_prompts)
- wall-time cap with incremental checkpoint flushing
- separate [PROGRAM] (up to target_prog) and paired [GRID] (up to target_grid) JSONL outputs
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from synth_arc_reverse import (  # noqa: E402
    RULE_FAMILIES,
    _SYSTEM_PROMPT,
    _USER_TEMPLATE,
    build_raw_arc_prompt,
    make_arc_records,
    validate_arc_candidate,
)
from common import extract_json_object  # noqa: E402

_PUNCT_RE = re.compile(r"[\s\u3000，。！？、；：（）()\[\]{}\"'“”‘’《》〈〉【】·…—\-_.,!?;:/\\|]+")


def norm_sha256(text: str) -> str:
    norm = _PUNCT_RE.sub("", str(text or "")).strip().lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def grid_sig(grid: list[list[int]]) -> str:
    return "".join(str(int(c)) for row in grid for c in row)


class FlexibleQEngineClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:18080/v1",
        model: str = "qwen4-35b-a3b",
        concurrency: int = 4,
        timeout_s: float = 120.0,
        api_key: str = "EMPTY",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.concurrency = max(1, min(int(concurrency), 4))
        self.timeout_s = timeout_s
        self.api_key = api_key
        self._sem = asyncio.Semaphore(self.concurrency)

    def _post_sync(self, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.8,
        max_tokens: int = 1600,
        enable_thinking: bool = False,
    ) -> str:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        async with self._sem:
            resp = await asyncio.to_thread(self._post_sync, body)
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        return content


def load_exclusions(path: Path | None) -> tuple[set[str], set[str]]:
    if not path or not path.exists():
        return set(), set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data.get("exact_prompts", [])), set(data.get("arc_grids", []))


def is_leaked(
    validated: dict[str, Any],
    prog_prompt: str,
    excl_prompts: set[str],
    excl_grids: set[str],
) -> str | None:
    if norm_sha256(prog_prompt) in excl_prompts:
        return "leak_exact_prompt"
    all_grids: list[list[list[int]]] = []
    for inp, out in validated["train_pairs"]:
        all_grids.append(inp)
        all_grids.append(out)
    all_grids.append(validated["test_pair"][0])
    all_grids.append(validated["test_pair"][1])
    for g in all_grids:
        sig = grid_sig(g)
        if len(sig) >= 4 and sig in excl_grids:
            return "leak_arc_grid"
    return None


async def run_v4_arc(
    *,
    target_prog: int,
    target_grid: int,
    max_attempts: int,
    wall_time_s: float,
    base_url: str,
    model: str,
    concurrency: int,
    enable_thinking: bool,
    exclusion_json: Path | None,
    prog_out: Path,
    grid_out: Path | None,
    stats_out: Path | None,
    seed: int,
    n_pairs: int,
    max_tokens: int,
) -> dict[str, Any]:
    excl_prompts, excl_grids = load_exclusions(exclusion_json)
    client = FlexibleQEngineClient(base_url=base_url, model=model, concurrency=concurrency)
    rng = random.Random(seed)

    seen_skeletons: set[str] = set()
    prog_rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    reject_reasons: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    attempts = 0
    accepted_tasks = 0
    leak_hits = 0

    prog_out.parent.mkdir(parents=True, exist_ok=True)
    prog_fh = prog_out.open("w", encoding="utf-8")
    grid_fh = None
    if grid_out is not None:
        grid_out.parent.mkdir(parents=True, exist_ok=True)
        grid_fh = grid_out.open("w", encoding="utf-8")

    t0 = time.perf_counter()
    deadline = t0 + wall_time_s if wall_time_s > 0 else float("inf")
    lock = asyncio.Lock()

    async def worker(worker_idx: int) -> None:
        nonlocal attempts, accepted_tasks, leak_hits
        while True:
            async with lock:
                if (
                    accepted_tasks >= target_prog
                    or attempts >= max_attempts
                    or time.perf_counter() >= deadline
                ):
                    return
                idx = attempts
                attempts += 1
                family, hint = RULE_FAMILIES[idx % len(RULE_FAMILIES)]
                local_seed = rng.randint(1, 10_000_000)

            user_prompt = _USER_TEMPLATE.format(
                family=family,
                hint=hint,
                seed_tag=f"v4-w{worker_idx}-i{idx}-s{local_seed}",
            )
            try:
                tok_budget = 2800 if enable_thinking else 1500
                raw = await client.complete(
                    _SYSTEM_PROMPT,
                    user_prompt,
                    temperature=0.8,
                    max_tokens=tok_budget,
                    enable_thinking=enable_thinking,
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
                if accepted_tasks >= target_prog or time.perf_counter() >= deadline:
                    return
                if validated["skeleton_hash"] in seen_skeletons:
                    reject_reasons["duplicate_ast_skeleton"] += 1
                    continue

                raw_prompt = build_raw_arc_prompt(
                    validated["train_pairs"], validated["test_pair"][0]
                )
                leak = is_leaked(validated, raw_prompt, excl_prompts, excl_grids)
                if leak:
                    leak_hits += 1
                    reject_reasons[leak] += 1
                    continue

                sample_id = f"v4_arc_{accepted_tasks:05d}"
                want_grid = (grid_fh is not None) and (len(grid_rows) < target_grid)
                recs, rec_err = make_arc_records(
                    validated,
                    sample_id=sample_id,
                    family=family,
                    description=desc,
                    emit_grid=want_grid,
                    max_tokens=max_tokens,
                )
                if rec_err or not recs:
                    reject_reasons[str(rec_err).split(":", 1)[0]] += 1
                    continue

                # Also check exact prompt hash against bank52
                if norm_sha256(recs[0]["prompt"]) in excl_prompts:
                    leak_hits += 1
                    reject_reasons["leak_exact_prompt_built"] += 1
                    continue

                recs[0]["meta"]["source"] = "v4_reverse_arc"
                recs[0]["meta"]["enable_thinking"] = enable_thinking
                seen_skeletons.add(validated["skeleton_hash"])
                prog_rows.append(recs[0])
                prog_fh.write(json.dumps(recs[0], ensure_ascii=False) + "\n")
                prog_fh.flush()

                if len(recs) > 1 and grid_fh is not None and len(grid_rows) < target_grid:
                    recs[1]["meta"]["source"] = "v4_reverse_arc"
                    recs[1]["meta"]["enable_thinking"] = enable_thinking
                    grid_rows.append(recs[1])
                    grid_fh.write(json.dumps(recs[1], ensure_ascii=False) + "\n")
                    grid_fh.flush()

                accepted_tasks += 1
                family_counts[family] += 1
                if accepted_tasks % 10 == 0 or accepted_tasks <= 5 or accepted_tasks == target_prog:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[V4-ARC] think={enable_thinking} prog={len(prog_rows)}/{target_prog} "
                        f"grid={len(grid_rows)}/{target_grid} att={attempts} "
                        f"rate={len(prog_rows)/max(elapsed/60,1e-6):.1f}/min "
                        f"elapsed={elapsed:.0f}s leak={leak_hits}",
                        flush=True,
                    )

    try:
        workers = [asyncio.create_task(worker(i)) for i in range(client.concurrency)]
        await asyncio.gather(*workers)
    finally:
        prog_fh.close()
        if grid_fh is not None:
            grid_fh.close()

    elapsed_s = time.perf_counter() - t0
    stats = {
        "factory": "synth_v4_arc",
        "enable_thinking": enable_thinking,
        "concurrency": client.concurrency,
        "model": model,
        "target_prog": target_prog,
        "target_grid": target_grid,
        "accepted_prog": len(prog_rows),
        "accepted_grid": len(grid_rows),
        "emitted_total": len(prog_rows) + len(grid_rows),
        "attempts": attempts,
        "sandbox_pass_rate": round(len(prog_rows) / max(1, attempts), 4),
        "unique_ast_skeletons": len(seen_skeletons),
        "elapsed_s": round(elapsed_s, 2),
        "prog_per_min": round(len(prog_rows) / max(elapsed_s / 60.0, 1e-6), 2),
        "rows_per_min": round((len(prog_rows) + len(grid_rows)) / max(elapsed_s / 60.0, 1e-6), 2),
        "bank52_leakage_hits_filtered": leak_hits,
        "family_counts": dict(sorted(family_counts.items())),
        "reject_reasons": dict(sorted(reject_reasons.items())),
        "prog_out": str(prog_out),
        "grid_out": str(grid_out) if grid_out else "",
    }
    if stats_out:
        stats_out.parent.mkdir(parents=True, exist_ok=True)
        stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-prog", type=int, default=600)
    ap.add_argument("--target-grid", type=int, default=300)
    ap.add_argument("--max-attempts", type=int, default=0)
    ap.add_argument("--wall-time-s", type=float, default=900.0)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--exclusion-json", type=Path, default=None)
    ap.add_argument("--prog-out", type=Path, required=True)
    ap.add_argument("--grid-out", type=Path, default=None)
    ap.add_argument("--stats-out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--n-pairs", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=3500)
    args = ap.parse_args()

    max_attempts = args.max_attempts if args.max_attempts > 0 else args.target_prog * 6
    stats = asyncio.run(
        run_v4_arc(
            target_prog=args.target_prog,
            target_grid=args.target_grid,
            max_attempts=max_attempts,
            wall_time_s=args.wall_time_s,
            base_url=args.base_url,
            model=args.model,
            concurrency=args.concurrency,
            enable_thinking=args.enable_thinking,
            exclusion_json=args.exclusion_json,
            prog_out=args.prog_out,
            grid_out=args.grid_out,
            stats_out=args.stats_out,
            seed=args.seed,
            n_pairs=max(4, min(args.n_pairs, 5)),
            max_tokens=args.max_tokens,
        )
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
