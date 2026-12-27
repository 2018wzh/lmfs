r"""Local Step 6 Audit for V4 Zero-Leakage Multimodal & Reasoning Data Factory.

Verifies across ALL 52 banks in bank52_exclusion_hashes.json:
- bank52_leakage_hits == 0 in every emitted JSONL file
- exact row counts per file & prefix, unique images
- sandbox pass rates & visual solvability rates from saved stats JSONs
- archetype coverage histograms
Writes d:\Workspace\lmfs\lmfs-champ\datasets\v4_raw\v4_harvest_audit.json.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

RAW_DIR = Path(__file__).resolve().parents[1] / "datasets" / "v4_raw"
EXCL_PATH = RAW_DIR / "bank52_exclusion_hashes.json"
OUT_PATH = RAW_DIR / "v4_harvest_audit.json"

_PUNCT_RE = re.compile(r"[\s\u3000，。！？、；：（）()\[\]{}\"'“”‘’《》〈〉【】·…—\-_.,!?;:/\\|]+")
_COMPACT_GRID_RE = re.compile(r"(?:^|[\n:：])([0-9]+(?:\n[0-9]+)*)(?=\n|$)")


def norm_text(s: str) -> str:
    return _PUNCT_RE.sub("", str(s or "")).strip().lower()


def norm_sha256(s: str) -> str:
    return hashlib.sha256(norm_text(s).encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def check_file_leakage(
    name: str,
    rows: list[dict[str, Any]],
    excl: dict[str, set[str]],
) -> dict[str, Any]:
    hits = Counter()
    prefix_counts = Counter()
    arch_counts = Counter()
    unique_images: set[str] = set()

    for r in rows:
        prefix_counts[r.get("prefix", "")] += 1
        meta = r.get("meta") or {}
        if "family" in meta:
            arch_counts[meta["family"]] += 1
        elif "category" in meta:
            arch_counts[meta["category"]] += 1
        elif "archetype" in meta:
            arch_counts[meta["archetype"]] += 1
        img = r.get("image") or ""
        if img:
            unique_images.add(img)

        prompt = str(r.get("prompt", ""))
        target = str(r.get("target", ""))
        kind = str(r.get("kind", ""))

        if norm_sha256(prompt) in excl["exact_prompts"]:
            hits["exact_prompt"] += 1
        if kind == "arc":
            for m in _COMPACT_GRID_RE.finditer(prompt):
                sig = m.group(1).replace("\n", "")
                if len(sig) >= 4 and sig in excl["arc_grids"]:
                    hits["arc_grid"] += 1
        elif kind == "riddle":
            if norm_text(prompt) in excl["riddle_prompts"]:
                hits["riddle_prompt"] += 1
            if norm_text(target) in excl["riddle_answers"]:
                hits["riddle_answer"] += 1
        elif kind == "picture":
            if norm_text(prompt) in excl["picture_prompts"]:
                hits["picture_prompt"] += 1
            if norm_text(target) in excl["picture_answers"]:
                hits["picture_answer"] += 1
        elif kind == "math":
            if norm_text(prompt) in excl["math_prompts"]:
                hits["math_prompt"] += 1

    return {
        "file": name,
        "rows": len(rows),
        "prefix_counts": dict(sorted(prefix_counts.items())),
        "unique_images": len(unique_images),
        "archetype_or_family_counts": dict(sorted(arch_counts.items())),
        "bank52_leakage_hits": sum(hits.values()),
        "leakage_breakdown": dict(hits),
    }


def main() -> int:
    excl_raw = json.loads(EXCL_PATH.read_text(encoding="utf-8"))
    excl = {
        k: set(excl_raw.get(k, []))
        for k in (
            "exact_prompts",
            "arc_grids",
            "riddle_prompts",
            "riddle_answers",
            "picture_prompts",
            "picture_answers",
            "math_prompts",
        )
    }

    target_files = [
        "v4_arc_prog.jsonl",
        "v4_arc_grid.jsonl",
        "v4_riddle.jsonl",
        "v4_math_diagrams.jsonl",
        "v4_picture_rebus.jsonl",
    ]
    file_audits = {}
    total_rows = 0
    total_leaks = 0
    for fname in target_files:
        rows = load_jsonl(RAW_DIR / fname)
        res = check_file_leakage(fname, rows, excl)
        file_audits[fname] = res
        total_rows += res["rows"]
        total_leaks += res["bank52_leakage_hits"]

    stats_files = {}
    for sname in [
        "pilot_off_stats.json",
        "pilot_on_stats.json",
        "v4_arc_stats.json",
        "v4_riddle_stats.json",
        "v4_math_stats.json",
        "v4_picture_stats.json",
    ]:
        p = RAW_DIR / sname
        if p.exists():
            stats_files[sname] = json.loads(p.read_text(encoding="utf-8"))

    audit = {
        "n_banks_checked": excl_raw.get("n_banks", 0),
        "total_emitted_rows": total_rows,
        "bank52_leakage_hits": total_leaks,
        "files": file_audits,
        "stats": stats_files,
    }
    OUT_PATH.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "n_banks_checked": audit["n_banks_checked"],
        "total_emitted_rows": total_rows,
        "bank52_leakage_hits": total_leaks,
        "row_counts": {k: v["rows"] for k, v in file_audits.items()},
        "out_path": str(OUT_PATH),
    }, ensure_ascii=False, indent=2))
    return 0 if total_leaks == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
