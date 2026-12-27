"""Build zero-leakage exclusion hashes across ALL 52 benchmark banks.

Outputs normalized hashes/keys ONLY to bank52_exclusion_hashes.json.
Never prints or logs any card prompt or answer content.
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
from pathlib import Path
from typing import Any

BANKS_GLOB = r"d:\Workspace\lmfs\final-bench\full\benchmark\banks\*\cards.json"
OUT_PATH = Path(r"d:\Workspace\lmfs\lmfs-champ\datasets\v4_raw\bank52_exclusion_hashes.json")

_PUNCT_RE = re.compile(r"[\s\u3000，。！？、；：（）()\[\]{}\"'“”‘’《》〈〉【】·…—\-_.,!?;:/\\|]+")
_GRID_RE = re.compile(r"\[\s*\[[\d,\s\[\]]+\]\s*\]")
_ALIAS_SPLIT_RE = re.compile(r"[/、或|｜,;，；]+")


def normalize_text(text: str) -> str:
    return _PUNCT_RE.sub("", str(text or "")).strip().lower()


def sha256_norm(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def extract_arc_grid_sigs(prompt: str) -> list[str]:
    sigs: list[str] = []
    for m in _GRID_RE.finditer(prompt or ""):
        try:
            mat = json.loads(m.group(0))
            if isinstance(mat, list) and mat and isinstance(mat[0], list):
                digits = "".join(str(int(c)) for row in mat for c in row)
                if len(digits) >= 4:
                    sigs.append(digits)
        except Exception:
            continue
    return sigs


def extract_riddle_question_core(prompt: str) -> str:
    s = str(prompt or "").strip()
    s = re.sub(r"^\[RIDDLE\]\s*", "", s)
    s = re.sub(r"^(?:脑筋急转弯|猜谜语|字谜|歇后语|成语谜语|谜语)[:：]\s*", "", s)
    s = re.sub(r"只写一个简短的谜底.*$", "", s)
    s = re.sub(r"只输出一个.*$", "", s)
    return normalize_text(s)


def split_picture_aliases(ref: Any) -> list[str]:
    if isinstance(ref, list):
        raw_items = [str(x) for x in ref]
    elif isinstance(ref, dict):
        raw_items = [str(ref.get("answer", "")), *(str(x) for x in ref.get("aliases", []))]
    else:
        raw_items = [str(ref or "")]
    out: list[str] = []
    for item in raw_items:
        for part in _ALIAS_SPLIT_RE.split(item):
            n = normalize_text(part)
            if n:
                out.append(n)
    return out


def extract_scalar_ref(ref: Any) -> str:
    if isinstance(ref, dict):
        return str(ref.get("answer", ref.get("reference", "")))
    if isinstance(ref, list):
        return str(ref[0]) if ref else ""
    return str(ref or "")


def collect_exclusions(paths: list[Path]) -> dict[str, Any]:
    """Build a comparison index in memory without exposing evaluation records."""
    if len(paths) != 52 or len({p.resolve() for p in paths}) != 52:
        raise ValueError("Expected 52 distinct banks")

    exact_prompts: set[str] = set()
    arc_grids: set[str] = set()
    riddle_prompts: set[str] = set()
    riddle_answers: set[str] = set()
    picture_prompts: set[str] = set()
    picture_answers: set[str] = set()
    math_prompts: set[str] = set()

    total_cards = 0
    kind_counts: dict[str, int] = {}

    for p in paths:
        cards = json.loads(Path(p).read_text(encoding="utf-8"))
        for c in cards:
            total_cards += 1
            kind = str(c.get("kind", "")).lower().strip()
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
            prompt = str(c.get("prompt", ""))
            ref = c.get("reference", "")

            if prompt:
                exact_prompts.add(sha256_norm(prompt))

            if kind == "arc":
                for sig in extract_arc_grid_sigs(prompt):
                    arc_grids.add(sig)
            elif kind == "riddle":
                if prompt:
                    riddle_prompts.add(normalize_text(prompt))
                    core = extract_riddle_question_core(prompt)
                    if core:
                        riddle_prompts.add(core)
                ans = extract_scalar_ref(ref)
                for part in _ALIAS_SPLIT_RE.split(ans):
                    n = normalize_text(part)
                    if n:
                        riddle_answers.add(n)
            elif kind == "picture":
                if prompt:
                    picture_prompts.add(normalize_text(prompt))
                for alias in split_picture_aliases(ref):
                    picture_answers.add(alias)
            elif kind == "math":
                if prompt:
                    math_prompts.add(normalize_text(prompt))

    payload = {
        "n_banks": len(paths),
        "total_cards": total_cards,
        "kind_counts": dict(sorted(kind_counts.items())),
        "exact_prompts": sorted(exact_prompts),
        "arc_grids": sorted(arc_grids),
        "riddle_prompts": sorted(riddle_prompts),
        "riddle_answers": sorted(riddle_answers),
        "picture_prompts": sorted(picture_prompts),
        "picture_answers": sorted(picture_answers),
        "math_prompts": sorted(math_prompts),
    }

    if total_cards != 832 or len(kind_counts) != 8 or set(kind_counts.values()) != {104}:
        raise ValueError("Expected 832 cards covering eight balanced tasks")
    return payload


def main() -> int:
    payload = collect_exclusions([Path(p) for p in sorted(glob.glob(BANKS_GLOB))])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print ONLY counts per bucket — never any card texts!
    summary = {
        "n_banks": payload["n_banks"],
        "total_cards": payload["total_cards"],
        "kind_counts": payload["kind_counts"],
        "bucket_counts": {
            "exact_prompts": len(payload["exact_prompts"]),
            "arc_grids": len(payload["arc_grids"]),
            "riddle_prompts": len(payload["riddle_prompts"]),
            "riddle_answers": len(payload["riddle_answers"]),
            "picture_prompts": len(payload["picture_prompts"]),
            "picture_answers": len(payload["picture_answers"]),
            "math_prompts": len(payload["math_prompts"]),
        },
        "out_path": str(OUT_PATH),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
