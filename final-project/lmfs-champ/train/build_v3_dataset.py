"""Build and strictly audit the frozen R12 V3 incremental training dataset.

Quotas:
- New V3 targets (5,152 total):
    object_ask=1600, object_guess=1400,
    code_rft=652, code_test=400, math_calc=500, poem=400, arc=200
- Stratified V2.5 replay (8,000 total):
    poem=1500, cast=1500, math=1200, code=1100,
    arc=900, picture=750, riddle=750, object=300

Strict compliance (FAIL CLOSED):
- Hard-fails if banks_dir, object_train, or unseen_48 is missing, unreadable,
  or loads 0 entries.
- Asserts Stage 1 UNSEEN_TARGETS_12 (12 primary) and unseen_targets_48.json
  (48 primary) are strictly disjoint (12 + 48 = 60).
- Hard-fails on ANY overlap against benchmark bank prompts, code signatures,
  ARC training grids, or image SHA256s.
- Hard-fails on ANY Object target (name + aliases, normalized) overlap against
  UNSEEN_TARGETS_12, unseen_targets_48.json, and (for new V3 rows)
  object_facts_train.json.
- Requires meta.target_name on new V3 object rows and asserts it NEVER appears
  inside [ASK] prompts (zero god-view leakage).
- Deduplicates exact (prompt, target) duplicates across merged V3 + Replay
  (allowing same prompt with DIFFERENT valid targets).
- Copies V3 images under `images/v3/...` while preserving V2.5 `images/v1/`
  and `images/v2/` with SHA256 conflict detection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

DEFAULT_SEED = 20261222

V3_NEW_QUOTAS: dict[str, int] = {
    "object_ask": 1600,
    "object_guess": 1400,
    "code_rft": 652,
    "code_test": 400,
    "math_calc": 500,
    "poem": 400,
    "arc": 200,
}

V25_REPLAY_QUOTAS: dict[str, int] = {
    "poem": 1500,
    "cast": 1500,
    "math": 1200,
    "code": 1100,
    "arc": 900,
    "picture": 750,
    "riddle": 750,
    "object": 300,
}

assert sum(V3_NEW_QUOTAS.values()) == 5152
assert sum(V25_REPLAY_QUOTAS.values()) == 8000

# Real Stage 1 12 UNSEEN_TARGETS matching experiments/object20/run_student_gate4.py
UNSEEN_TARGETS_12_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("剪刀", ()),
    ("加湿器", ()),
    ("考拉", ("树袋熊",)),
    ("煎饼果子", ()),
    ("手风琴", ()),
    ("击剑", ()),
    ("自由女神像", ()),
    ("兽医", ("动物医生",)),
    ("含羞草", ()),
    ("热气球", ()),
    ("极光", ("北极光", "南极光")),
    ("修正带", ("涂改带",)),
)

UNSEEN_TARGETS_12: tuple[str, ...] = tuple(name for name, _ in UNSEEN_TARGETS_12_SPECS)

_V3_PREFERRED_FILES: tuple[str, ...] = (
    "object_ask.jsonl",
    "object_guess.jsonl",
    "code_rft.jsonl",
    "code_test.jsonl",
    "math_calc.jsonl",
    "poem_protect.jsonl",
    "arc_prog.jsonl",
)

_WS_PUNCT_RE = re.compile(r"[\s。.,，！!？?\"'“”‘’()（）\[\]{}:：;；、\-—_]+")
_DEF_SIG_RE = re.compile(r"(?m)^\s*def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)")
_ARC_GRID_RE = re.compile(r"\[\s*(?:\[\s*\d+(?:\s*,\s*\d+)*\s*\]\s*,?\s*)+\]")


def norm_text(s: str) -> str:
    return _WS_PUNCT_RE.sub("", (s or "").strip().lower())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_code_signatures(text: str) -> set[str]:
    sigs: set[str] = set()
    for m in _DEF_SIG_RE.finditer(text or ""):
        name = m.group(1).strip()
        args = re.sub(r"\s+", "", m.group(2).strip())
        sigs.add(f"def {name}({args})")
    return sigs


def extract_arc_grids(text: str) -> set[str]:
    grids: set[str] = set()
    for m in _ARC_GRID_RE.finditer(text or ""):
        g = re.sub(r"\s+", "", m.group(0))
        if len(g) >= 9:  # skip tiny 1x1 tokens
            grids.add(g)
    return grids


def get_unseen_12_primary_set() -> set[str]:
    return {norm_text(name) for name, _ in UNSEEN_TARGETS_12_SPECS if norm_text(name)}


def get_unseen_12_target_set() -> set[str]:
    out: set[str] = set()
    for name, aliases in UNSEEN_TARGETS_12_SPECS:
        n = norm_text(name)
        if n:
            out.add(n)
        for alias in aliases:
            na = norm_text(alias)
            if na:
                out.add(na)
    return out


def assert_unseen_target_sets_disjoint(
    unseen_12_primary: set[str],
    unseen_48_primary: set[str],
) -> None:
    """Assert Stage 1 (12) and Stage 2 (48) primary target sets are strictly disjoint (60 total)."""
    if len(unseen_12_primary) != 12:
        raise ValueError(f"Expected 12 primary UNSEEN_TARGETS_12, got {len(unseen_12_primary)}")
    if len(unseen_48_primary) != 48:
        raise ValueError(f"Expected 48 primary unseen_targets_48, got {len(unseen_48_primary)}")
    overlap = unseen_12_primary & unseen_48_primary
    if overlap:
        raise ValueError(f"UNSEEN_TARGETS_12 and unseen_targets_48 overlap: {sorted(overlap)}")
    union_n = len(unseen_12_primary | unseen_48_primary)
    if union_n != 60:
        raise ValueError(f"Expected 60 disjoint unseen primary targets, got {union_n}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(f"Missing JSONL: {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def load_jsonl_or_dir(path: Path, *, preferred_names: tuple[str, ...] = ()) -> tuple[list[dict[str, Any]], Path]:
    """Load rows from a single JSONL file or a directory of JSONLs."""
    if not path.exists():
        raise FileNotFoundError(f"Missing input path: {path}")
    if path.is_file():
        return load_jsonl(path), path.parent
    if not path.is_dir():
        raise ValueError(f"Input path is neither file nor directory: {path}")

    seen_files: set[Path] = set()
    files: list[Path] = []
    for name in preferred_names:
        cand = path / name
        if cand.is_file():
            resolved = cand.resolve()
            if resolved not in seen_files:
                seen_files.add(resolved)
                files.append(cand)
    for cand in sorted(path.glob("*.jsonl")):
        resolved = cand.resolve()
        if resolved not in seen_files:
            seen_files.add(resolved)
            files.append(cand)
    if not files:
        raise FileNotFoundError(f"No .jsonl files found in directory: {path}")

    rows: list[dict[str, Any]] = []
    for f in files:
        rows.extend(load_jsonl(f))
    return rows, path


def _parse_object_targets_json(path: Path | None) -> tuple[set[str], set[str]]:
    """Load (all_names_and_aliases, primary_names) normalized. FAIL CLOSED."""
    if path is None:
        raise ValueError("Required object target JSON path is None (fail-closed)")
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Missing object target JSON: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"Unreadable object target JSON {path}: {exc}") from exc

    items = data.get("targets", data) if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError(f"Object target JSON loaded 0 entries: {path}")

    all_set: set[str] = set()
    primary_set: set[str] = set()
    for t in items:
        if isinstance(t, str):
            n = norm_text(t)
            if n:
                primary_set.add(n)
                all_set.add(n)
        elif isinstance(t, dict):
            name_val = norm_text(str(t.get("name") or ""))
            if name_val:
                primary_set.add(name_val)
                all_set.add(name_val)
            for alias in t.get("aliases") or []:
                av = norm_text(str(alias))
                if av:
                    all_set.add(av)
    if not all_set or not primary_set:
        raise ValueError(f"Object target JSON produced 0 normalized entries: {path}")
    return all_set, primary_set


def load_object_target_set(path: Path | None) -> set[str]:
    """Load normalized target names + aliases from a JSON target file (fail-closed)."""
    all_set, _ = _parse_object_targets_json(path)
    return all_set


def load_object_primary_names(path: Path | None) -> set[str]:
    """Load normalized primary target names from a JSON target file (fail-closed)."""
    _, primary_set = _parse_object_targets_json(path)
    return primary_set


def extract_row_object_targets(row: dict[str, Any]) -> set[str]:
    """Extract normalized candidate object target names/aliases from a training row."""
    out: set[str] = set()
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    for key in ("target_name", "object_name", "answer_name"):
        val = meta.get(key)
        if val:
            n = norm_text(str(val))
            if n:
                out.add(n)
    for alias in meta.get("aliases") or []:
        n = norm_text(str(alias))
        if n:
            out.add(n)
    if row.get("kind") == "object" or str(row.get("prefix", "")).startswith("[GUESS"):
        tgt = row.get("target")
        if isinstance(tgt, str) and len(tgt.strip()) <= 24:
            clean_t = tgt.strip()
            if not any(ch in clean_t for ch in ("？", "?", "、", "\n", "：")):
                n = norm_text(clean_t)
                if n:
                    out.add(n)
    return out


def load_bank_fingerprints(banks_dir: Path | None) -> dict[str, set[str]]:
    """Collect normalized prompts, code signatures, ARC grids, and image SHA256s from all banks.

    FAIL CLOSED: raises FileNotFoundError / ValueError if missing, unreadable, or 0 entries loaded.
    """
    if banks_dir is None:
        raise ValueError("Required --banks-dir is None (fail-closed)")
    if not banks_dir.exists() or not banks_dir.is_dir():
        raise FileNotFoundError(f"Missing banks directory: {banks_dir}")

    fps: dict[str, set[str]] = {
        "prompts": set(),
        "code_sigs": set(),
        "arc_grids": set(),
        "image_sha256": set(),
    }
    cards_files = sorted(banks_dir.rglob("cards.json"))
    if not cards_files:
        raise ValueError(f"No cards.json files found in banks_dir: {banks_dir}")

    for cards_path in cards_files:
        try:
            raw = json.loads(cards_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            raise ValueError(f"Unreadable cards.json {cards_path}: {exc}") from exc
        cards = raw if isinstance(raw, list) else raw.get("cards", [])
        for c in cards:
            prompt = str(c.get("prompt") or "")
            np = norm_text(prompt)
            if np:
                fps["prompts"].add(np)
            kind = str(c.get("kind") or "")
            if kind == "code":
                fps["code_sigs"].update(extract_code_signatures(prompt))
            if kind == "arc":
                fps["arc_grids"].update(extract_arc_grids(prompt))
            img = c.get("image")
            if isinstance(img, str) and img and not img.startswith("data:"):
                img_path = cards_path.parent / img
                if img_path.is_file():
                    fps["image_sha256"].add(file_sha256(img_path))

    if not fps["prompts"]:
        raise ValueError(f"Loaded 0 prompts from banks_dir: {banks_dir}")
    return fps


def _classify_v3_bucket(row: dict[str, Any]) -> str | None:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    explicit = meta.get("v3_bucket") or row.get("v3_bucket")
    if explicit in V3_NEW_QUOTAS:
        return str(explicit)
    kind = str(row.get("kind") or "").lower()
    prefix = str(row.get("prefix") or "").strip().upper()
    if kind == "object_ask" or (kind == "object" and prefix.startswith("[ASK]")):
        return "object_ask"
    if kind == "object_guess" or (kind == "object" and prefix.startswith("[GUESS]")):
        return "object_guess"
    if kind == "code_rft" or (kind == "code" and prefix.startswith("[CODE]")):
        return "code_rft"
    if kind == "code_test" or prefix.startswith("[TEST]"):
        return "code_test"
    if kind == "math_calc" or prefix.startswith("[CALC]"):
        return "math_calc"
    if kind == "poem":
        return "poem"
    if kind == "arc":
        return "arc"
    return None


def sample_quotas(
    rows: list[dict[str, Any]],
    quotas: dict[str, int],
    key_fn,
    *,
    seed: int = DEFAULT_SEED,
    allow_partial: bool = False,
    label: str = "pool",
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        k = key_fn(r)
        if k in quotas:
            buckets[k].append(r)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    report: dict[str, dict[str, int]] = {}
    shortfalls: list[str] = []

    for k, target_n in quotas.items():
        pool = list(buckets.get(k, []))
        rng.shuffle(pool)
        take = min(target_n, len(pool))
        selected.extend(pool[:take])
        report[k] = {
            "target": target_n,
            "available": len(pool),
            "selected": take,
            "shortfall": target_n - take,
        }
        if take < target_n:
            shortfalls.append(f"{k}: {take}/{target_n}")

    if shortfalls and not allow_partial:
        raise ValueError(f"{label} quota shortfall (pass --allow-partial to accept): " + ", ".join(shortfalls))
    return selected, report


def _is_object_bucket(row: dict[str, Any]) -> bool:
    bucket = _classify_v3_bucket(row)
    return bucket in ("object_ask", "object_guess") or str(row.get("kind") or "").lower() == "object"


def audit_leakage(
    v3_new_rows: Iterable[dict[str, Any]],
    replay_rows: Iterable[dict[str, Any]],
    *,
    bank_fps: dict[str, set[str]],
    object_train_targets: set[str],
    unseen_12_targets: set[str],
    unseen_48_targets: set[str],
    v3_root: Path | None = None,
    replay_root: Path | None = None,
) -> dict[str, Any]:
    """Run strict zero-leakage assertions. Raises ValueError on ANY hit."""
    hits: dict[str, list[str]] = {
        "bank_prompt": [],
        "bank_code_sig": [],
        "bank_arc_grid": [],
        "bank_image_sha256": [],
        "object_unseen_12": [],
        "object_unseen_48": [],
        "object_train_overlap_new": [],
        "object_missing_target_name_new": [],
        "object_ask_target_leak_new": [],
    }
    sha_cache: dict[Path, str] = {}

    def _get_sha(p: Path) -> str:
        if p not in sha_cache:
            sha_cache[p] = file_sha256(p)
        return sha_cache[p]

    for split_name, rows, img_root, is_new_v3 in (
        ("v3_new", v3_new_rows, v3_root, True),
        ("replay", replay_rows, replay_root, False),
    ):
        for r in rows:
            rid = str(r.get("id") or f"{split_name}:anon")
            prompt = str(r.get("prompt") or "")
            prefix = str(r.get("prefix") or "").strip().upper()
            np = norm_text(prompt)
            if np and np in bank_fps.get("prompts", set()):
                hits["bank_prompt"].append(rid)

            for sig in extract_code_signatures(prompt):
                if sig in bank_fps.get("code_sigs", set()):
                    hits["bank_code_sig"].append(f"{rid}:{sig}")

            for grid in extract_arc_grids(prompt):
                if grid in bank_fps.get("arc_grids", set()):
                    hits["bank_arc_grid"].append(rid)

            img_rel = r.get("image")
            if img_rel and img_root is not None:
                p = img_root / str(img_rel)
                if p.is_file() and _get_sha(p) in bank_fps.get("image_sha256", set()):
                    hits["bank_image_sha256"].append(f"{rid}:{img_rel}")

            if is_new_v3 and _is_object_bucket(r):
                meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
                raw_tgt_name = str(meta.get("target_name") or "").strip()
                if not raw_tgt_name:
                    hits["object_missing_target_name_new"].append(rid)
                else:
                    bucket = _classify_v3_bucket(r)
                    if bucket == "object_ask" or prefix.startswith("[ASK]"):
                        norm_tgt = norm_text(raw_tgt_name)
                        if (raw_tgt_name in prompt) or (norm_tgt and len(norm_tgt) >= 2 and norm_tgt in np):
                            hits["object_ask_target_leak_new"].append(f"{rid}:{raw_tgt_name}")

            obj_targets = extract_row_object_targets(r)
            for t in obj_targets:
                if t in unseen_12_targets:
                    hits["object_unseen_12"].append(f"{rid}:{t}")
                if t in unseen_48_targets:
                    hits["object_unseen_48"].append(f"{rid}:{t}")
                if is_new_v3 and t in object_train_targets:
                    hits["object_train_overlap_new"].append(f"{rid}:{t}")

    counts = {k: len(v) for k, v in hits.items()}
    total_hits = sum(counts.values())
    if total_hits > 0:
        detail = {k: v[:5] for k, v in hits.items() if v}
        raise ValueError(f"LEAKAGE AUDIT FAILED ({total_hits} hits): {json.dumps(detail, ensure_ascii=False)}")
    return {"passed": True, "total_hits": 0, "hit_counts": counts}


def dedup_exact_prompt_target(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate exact (prompt, target) pairs while preserving same prompt with different targets."""
    seen: set[tuple[str, str]] = set()
    kept: list[dict[str, Any]] = []
    dropped = 0
    for r in rows:
        key = (str(r.get("prompt") or ""), str(r.get("target") or ""))
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(r)
    return kept, dropped


def copy_image_namespaced(
    src_root: Path,
    rel_path: str,
    out_dir: Path,
    namespace: str,
    sha_registry: dict[str, str],
) -> str:
    """Copy an image into out_dir/images/<namespace>/... with SHA256 conflict detection."""
    src_path = src_root / rel_path
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing image asset: {src_path}")
    src_sha = file_sha256(src_path)

    rel_norm = rel_path.replace("\\", "/").lstrip("/")
    if rel_norm.startswith("images/v1/") or rel_norm.startswith("images/v2/") or rel_norm.startswith("images/v3/"):
        dst_rel = rel_norm
    else:
        stripped = rel_norm.removeprefix("images/")
        dst_rel = f"images/{namespace}/{stripped}"

    dst_path = out_dir / dst_rel
    if dst_rel in sha_registry:
        if sha_registry[dst_rel] != src_sha:
            raise ValueError(f"Image SHA256 conflict for {dst_rel}: {sha_registry[dst_rel]} != {src_sha}")
        return dst_rel

    if dst_path.exists():
        existing_sha = file_sha256(dst_path)
        if existing_sha != src_sha:
            raise ValueError(f"Existing image SHA256 conflict at {dst_path}: {existing_sha} != {src_sha}")
    else:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)
    sha_registry[dst_rel] = src_sha
    return dst_rel


def build_v3_dataset(
    *,
    v3_candidates_path: Path,
    v25_replay_path: Path,
    out_dir: Path,
    banks_dir: Path | None,
    object_train_path: Path | None,
    unseen_48_path: Path | None,
    allow_partial: bool = False,
    seed: int = DEFAULT_SEED,
    assert_disjoint_60: bool = True,
) -> dict[str, Any]:
    # FAIL CLOSED: validate all leakage reference indexes BEFORE building.
    bank_fps = load_bank_fingerprints(banks_dir)
    obj_train_set = load_object_target_set(object_train_path)
    unseen_12_set = get_unseen_12_target_set()
    unseen_12_primary = get_unseen_12_primary_set()
    unseen_48_set, unseen_48_primary = _parse_object_targets_json(unseen_48_path)
    if assert_disjoint_60:
        assert_unseen_target_sets_disjoint(unseen_12_primary, unseen_48_primary)

    v3_rows_raw, v3_root = load_jsonl_or_dir(v3_candidates_path, preferred_names=_V3_PREFERRED_FILES)
    replay_rows_raw, replay_root = load_jsonl_or_dir(v25_replay_path)

    # Deduplicate exact (prompt, target) duplicates before sampling per pool
    v3_rows, v3_pool_dedup_dropped = dedup_exact_prompt_target(v3_rows_raw)
    replay_rows, replay_pool_dedup_dropped = dedup_exact_prompt_target(replay_rows_raw)

    sel_v3, v3_quota_report = sample_quotas(
        v3_rows,
        V3_NEW_QUOTAS,
        _classify_v3_bucket,
        seed=seed,
        allow_partial=allow_partial,
        label="v3_new",
    )
    sel_replay, replay_quota_report = sample_quotas(
        replay_rows,
        V25_REPLAY_QUOTAS,
        lambda r: str(r.get("kind") or "").lower(),
        seed=seed + 1,
        allow_partial=allow_partial,
        label="v25_replay",
    )

    leakage_audit = audit_leakage(
        sel_v3,
        sel_replay,
        bank_fps=bank_fps,
        object_train_targets=obj_train_set,
        unseen_12_targets=unseen_12_set,
        unseen_48_targets=unseen_48_set,
        v3_root=v3_root,
        replay_root=replay_root,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    sha_registry: dict[str, str] = {}
    copied_images = Counter()

    merged_raw: list[dict[str, Any]] = []
    for row in sel_replay:
        new_row = dict(row)
        img = new_row.get("image")
        if img:
            new_rel = copy_image_namespaced(replay_root, str(img), out_dir, "v2", sha_registry)
            new_row["image"] = new_rel
            copied_images[new_rel.split("/", 2)[1]] += 1
        meta = dict(new_row.get("meta") or {})
        meta.setdefault("source_split", "v25_replay")
        new_row["meta"] = meta
        merged_raw.append(new_row)

    v3_new_prompts: set[str] = set()
    v3_new_bucket_counts: Counter[str] = Counter()
    for row in sel_v3:
        new_row = dict(row)
        bucket = _classify_v3_bucket(new_row)
        if bucket in ("object_ask", "object_guess"):
            new_row["kind"] = "object"
        img = new_row.get("image")
        if img:
            new_rel = copy_image_namespaced(v3_root, str(img), out_dir, "v3", sha_registry)
            new_row["image"] = new_rel
            copied_images[new_rel.split("/", 2)[1]] += 1
        meta = dict(new_row.get("meta") or {})
        meta.setdefault("source_split", "v3_new")
        if bucket:
            meta["v3_bucket"] = bucket
            v3_new_bucket_counts[bucket] += 1
        new_row["meta"] = meta
        v3_new_prompts.add(str(new_row.get("prompt") or ""))
        merged_raw.append(new_row)

    # Deduplicate exact (prompt, target) across merged V3 + Replay
    merged, cross_dedup_dropped = dedup_exact_prompt_target(merged_raw)
    exact_dedup_dropped = v3_pool_dedup_dropped + replay_pool_dedup_dropped + cross_dedup_dropped
    replay_prompts = {str(r.get("prompt") or "") for r in merged if (r.get("meta") or {}).get("source_split") == "v25_replay"}
    total_prompts = {str(r.get("prompt") or "") for r in merged}

    rng = random.Random(seed + 2)
    rng.shuffle(merged)

    out_jsonl = out_dir / "v3_train.jsonl"
    out_jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged),
        encoding="utf-8",
    )

    audit = {
        "recipe": "R12_V3_incremental_mix",
        "seed": seed,
        "allow_partial": allow_partial,
        "total_rows": len(merged),
        "v3_new_total": len(sel_v3),
        "v3_new_target_total": sum(V3_NEW_QUOTAS.values()),
        "v25_replay_total": len(sel_replay),
        "v25_replay_target_total": sum(V25_REPLAY_QUOTAS.values()),
        "exact_dedup_dropped": exact_dedup_dropped,
        "exact_dedup_detail": {
            "v3_pool": v3_pool_dedup_dropped,
            "replay_pool": replay_pool_dedup_dropped,
            "cross_merged": cross_dedup_dropped,
        },
        "new_question_coverage": {
            "v3_new_unique_prompts": len(v3_new_prompts),
            "replay_unique_prompts": len(replay_prompts),
            "total_unique_prompts": len(total_prompts),
            "v3_new_only_prompts": len(v3_new_prompts - replay_prompts),
        },
        "v3_new_bucket_counts": dict(v3_new_bucket_counts),
        "v3_new_quotas": v3_quota_report,
        "v25_replay_quotas": replay_quota_report,
        "reference_index_sizes": {
            "bank_prompts": len(bank_fps["prompts"]),
            "bank_code_sigs": len(bank_fps["code_sigs"]),
            "bank_arc_grids": len(bank_fps["arc_grids"]),
            "bank_image_sha256": len(bank_fps["image_sha256"]),
            "object_train_targets": len(obj_train_set),
            "unseen_12_primary": len(unseen_12_primary),
            "unseen_12_all": len(unseen_12_set),
            "unseen_48_primary": len(unseen_48_primary),
            "unseen_48_all": len(unseen_48_set),
        },
        "copied_image_namespaces": dict(copied_images),
        "unique_images": len(sha_registry),
        "leakage_audit": leakage_audit,
        "output_jsonl": str(out_jsonl),
        "dataset_sha256": file_sha256(out_jsonl),
    }
    audit_path = out_dir / "v3_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen R12 V3 dataset with strict fail-closed leakage audit.")
    parser.add_argument("--v3-candidates", type=Path, required=True, help="Single JSONL or directory of JSONLs")
    parser.add_argument("--v25-replay", type=Path, required=True, help="Single JSONL or directory of JSONLs")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--banks-dir", type=Path, required=True, help="Benchmark banks directory (required, fail-closed)")
    parser.add_argument("--object-train", type=Path, default=Path("experiments/object20/object_facts_train.json"))
    parser.add_argument("--unseen-48", type=Path, default=Path("experiments/object20/unseen_targets_48.json"))
    parser.add_argument("--allow-partial", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    audit = build_v3_dataset(
        v3_candidates_path=args.v3_candidates,
        v25_replay_path=args.v25_replay,
        out_dir=args.out_dir,
        banks_dir=args.banks_dir,
        object_train_path=args.object_train,
        unseen_48_path=args.unseen_48,
        allow_partial=args.allow_partial,
        seed=args.seed,
    )
    print(json.dumps({
        "total_rows": audit["total_rows"],
        "v3_new_total": audit["v3_new_total"],
        "v25_replay_total": audit["v25_replay_total"],
        "exact_dedup_dropped": audit["exact_dedup_dropped"],
        "leakage_passed": audit["leakage_audit"]["passed"],
        "output_jsonl": audit["output_jsonl"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
