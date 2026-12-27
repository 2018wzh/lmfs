"""Deterministic, auditable V1 dataset cleaner and V1+V2 merger CLI.

Usage (dry-run audit only, never writes dataset files):
    python train/clean_v1_dataset.py \
        --v1-dir /data/lmfs2026/wzhgjz/final_project/datasets/v1 \
        --dry-run \
        --report reports/w7d_v1_clean_dryrun.json

Usage (clean V1 and optionally merge validated V2 into a new directory):
    python train/clean_v1_dataset.py \
        --v1-dir datasets/v1 \
        --v2-dir datasets/v2 \
        --out-dir datasets/v2_merged \
        --report reports/v2_merged_audit.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from contracts.validate_dataset import validate_record  # noqa: E402

TASKS: tuple[str, ...] = ("arc", "cast", "code", "math", "object", "picture", "poem", "riddle")

_CODE_TEMPLATE_RE = re.compile(r"\bhits\s*=\s*set\s*\(\s*pos\s*\)")
_MATH_ROUND_PROMPT_RE = re.compile(
    r"(整数|取整|四舍五入|保留整数|向下取整|向上取整|舍去小数|保留\s*0\s*位|"
    r"nearest\s+integer|integer\s+part|round\s+to(?:\s+the\s+nearest)?\s+integer)",
    re.IGNORECASE,
)
_MATH_BLIND_TRUNC_RE = re.compile(r"\bint\s*\(\s*result\s*\)|\bprint\s*\(\s*int\s*\(|\bround\s*\(\s*result\s*\)")
_MATH_UNDEF_MEAN_CALL_RE = re.compile(r"(?<![.\w])mean\s*\(")
_MATH_MEAN_DEF_RE = re.compile(
    r"\bdef\s+mean\s*\(|\bmean\s*=|\bfrom\s+statistics\s+import\b[^\n]*\bmean\b|"
    r"\bfrom\s+numpy\s+import\b[^\n]*\bmean\b",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_leakage_index(leakage_index_path: Path) -> tuple[set[str], set[str], list[tuple[str, str, set[str]]]]:
    """Load frozen cross-version leakage fingerprints from leakage_index.json."""
    index = json.loads(leakage_index_path.read_text(encoding="utf-8"))
    if index.get("version") != 3:
        raise ValueError(f"Unsupported leakage_index version: {index.get('version')!r} (expected 3)")
    prompt_hashes = set(index["prompt_hashes"])
    image_hashes = set(index["image_hashes"])
    ngrams: list[tuple[str, str, set[str]]] = [
        (src_id, src_kind, set(ng)) for src_id, src_kind, ng in index["ngram_index"]
    ]
    ngrams.extend(
        (src_id, src_kind, set(ng)) for src_id, src_kind, ng in index.get("object_index", ())
    )
    return prompt_hashes, image_hashes, ngrams


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip("\n")
        return "\n".join(lines[1:]).strip("\n")
    return s


def _parse_ast(code: str) -> ast.Module | None:
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError):
        return None


def _is_degenerate_double_flip(tree: ast.Module) -> bool:
    """Detect ARC [PROGRAM] rows with `def first` + `def second` doing identical flip/reverse ops."""
    defs = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in ("first", "second")
    }
    if "first" not in defs or "second" not in defs:
        return False

    first_src = ast.unparse(defs["first"].body) if hasattr(ast, "unparse") else ast.dump(defs["first"].body)
    second_src = ast.unparse(defs["second"].body) if hasattr(ast, "unparse") else ast.dump(defs["second"].body)
    if first_src != second_src:
        return False

    # Require a self-inverse flip/reverse pattern in the shared body.
    return bool(re.search(r"\[::-1\]|\breversed\s*\(", first_src))


def check_clean_rule(task: str, rec: dict[str, Any]) -> str | None:
    """Return drop rule name if the record violates deterministic cleaning rules, else None."""
    prefix = str(rec.get("prefix", "")).strip()
    prompt = str(rec.get("prompt", ""))
    target = str(rec.get("target", ""))

    if task == "code" and prefix == "[CODE]":
        code = _strip_fences(target)
        if _CODE_TEMPLATE_RE.search(code):
            return "code_hits_set_pos_template"
        if _parse_ast(code) is None:
            return "code_ast_syntax_error"
        return None

    if task == "math" and prefix == "[CALC]":
        code = _strip_fences(target)
        if _MATH_BLIND_TRUNC_RE.search(code) and not _MATH_ROUND_PROMPT_RE.search(prompt):
            return "math_blind_int_truncation"
        if _MATH_UNDEF_MEAN_CALL_RE.search(code) and not _MATH_MEAN_DEF_RE.search(code):
            return "math_undefined_mean"
        if _parse_ast(code) is None:
            return "math_calc_ast_syntax_error"
        return None

    if task == "arc" and prefix == "[PROGRAM]":
        code = _strip_fences(target)
        tree = _parse_ast(code)
        if tree is None:
            return "arc_program_ast_syntax_error"
        if _is_degenerate_double_flip(tree):
            return "arc_degenerate_double_flip"
        return None

    return None


def _is_inside_or_equal(path: Path, base: Path) -> bool:
    p = path.resolve()
    b = base.resolve()
    return p == b or b in p.parents


def _load_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:L{line_no}: expected JSON object")
            rows.append((line_no, obj))
    return rows


def _resolve_namespaced_image_target(img_rel: str, source_tag: str) -> Path:
    """Map a relative image path into images/<source_tag>/... while rejecting absolute/traversal paths."""
    raw = img_rel.strip().replace("\\", "/")
    p = Path(raw)
    if p.is_absolute() or raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()):
        raise ValueError(f"Absolute image path rejected for source {source_tag!r}: {img_rel!r}")
    if ".." in p.parts:
        raise ValueError(f"Path traversal in image path rejected for source {source_tag!r}: {img_rel!r}")
    parts = [part for part in p.parts if part not in ("", ".")]
    if not parts:
        raise ValueError(f"Empty image path rejected for source {source_tag!r}: {img_rel!r}")
    inner_parts = parts[1:] if parts[0] == "images" else parts
    if not inner_parts:
        raise ValueError(f"Image path has no filename for source {source_tag!r}: {img_rel!r}")
    return Path("images") / source_tag / Path(*inner_parts)


def _copy_or_link_image(
    src: Path,
    dst: Path,
    *,
    symlink: bool = False,
    sha_cache: dict[Path, str] | None = None,
) -> tuple[str, bool]:
    """Copy or symlink src -> dst, asserting SHA256 equality if dst already exists.

    Returns (sha256, newly_written).
    """
    src_resolved = src.resolve()
    if sha_cache is not None and src_resolved in sha_cache:
        src_sha = sha_cache[src_resolved]
    else:
        src_sha = sha256_file(src_resolved)
        if sha_cache is not None:
            sha_cache[src_resolved] = src_sha

    if dst.exists() or dst.is_symlink():
        dst_sha = sha256_file(dst)
        if dst_sha != src_sha:
            raise ValueError(
                f"Image hash conflict at {dst}: src={src} ({src_sha}) != dst ({dst_sha})"
            )
        return src_sha, False

    dst.parent.mkdir(parents=True, exist_ok=True)
    if symlink:
        os.symlink(src_resolved, dst)
    else:
        shutil.copy2(src_resolved, dst)
    return src_sha, True


def _clean_task_records(
    task: str,
    input_path: Path,
    dataset_root: Path,
    *,
    source_tag: str,
    apply_clean_rules: bool,
    drop_v1_arc_program: bool = False,
    eval_prompt_hashes: set[str],
    eval_image_hashes: set[str],
    eval_ngram_index: list[tuple[str, str, set[str]]],
    seen_ids: set[str],
    seen_pt: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_rows = _load_jsonl(input_path)
    kept: list[dict[str, Any]] = []
    rule_counts: Counter[str] = Counter()
    dropped_by_rule: dict[str, list[str]] = {}
    validation_errors: list[str] = []
    leakage_errors: list[str] = []

    for line_no, rec in raw_rows:
        rid = str(rec.get("id", f"{source_tag}:{task}:L{line_no}"))
        if (
            drop_v1_arc_program
            and source_tag == "v1"
            and task == "arc"
            and str(rec.get("prefix", "")).strip() == "[PROGRAM]"
        ):
            rule_counts["v1_arc_program_template_replaced_by_v2"] += 1
            dropped_by_rule.setdefault("v1_arc_program_template_replaced_by_v2", []).append(rid)
            continue

        if apply_clean_rules:
            rule = check_clean_rule(task, rec)
            if rule is not None:
                rule_counts[rule] += 1
                dropped_by_rule.setdefault(rule, []).append(rid)
                continue

        errs = validate_record(
            rec,
            line_no,
            dataset_root,
            eval_prompt_hashes,
            eval_ngram_index,
            seen_ids,
            seen_pt,
            check_sandbox=False,
            eval_image_hashes=eval_image_hashes,
        )
        if errs:
            for e in errs:
                validation_errors.append(f"{source_tag}:{task}:{rid}: {e}")
                if "LEAKAGE" in e:
                    leakage_errors.append(f"{source_tag}:{task}:{rid}: {e}")
            rule_counts["contract_validation_error"] += 1
            dropped_by_rule.setdefault("contract_validation_error", []).append(rid)
            continue

        kept.append(rec)

    stats = {
        "source": source_tag,
        "input_file": str(input_path),
        "input_count": len(raw_rows),
        "kept_count": len(kept),
        "dropped_count": sum(rule_counts.values()),
        "dropped_rule_counts": dict(sorted(rule_counts.items())),
        "dropped_ids_by_rule": {k: sorted(v) for k, v in sorted(dropped_by_rule.items())},
        "validation_errors": validation_errors,
        "leakage_errors": leakage_errors,
    }
    return kept, stats


def clean_and_merge(
    v1_dir: Path,
    *,
    v2_dir: Path | None = None,
    out_dir: Path | None = None,
    dry_run: bool = False,
    leakage_index_path: Path | None = None,
    link_images: bool = False,
    drop_v1_arc_program: bool = False,
) -> dict[str, Any]:
    v1_dir = v1_dir.resolve()
    if not v1_dir.is_dir():
        raise FileNotFoundError(f"v1-dir not found: {v1_dir}")
    if v2_dir is not None:
        v2_dir = v2_dir.resolve()
        if not v2_dir.is_dir():
            raise FileNotFoundError(f"v2-dir not found: {v2_dir}")

    write_outputs = (out_dir is not None) and (not dry_run)
    if write_outputs and out_dir is not None:
        resolved_out = out_dir.resolve()
        if _is_inside_or_equal(resolved_out, v1_dir):
            raise ValueError(f"Refusing to write output inside or equal to --v1-dir: {resolved_out}")
        if v2_dir is not None and _is_inside_or_equal(resolved_out, v2_dir):
            raise ValueError(f"Refusing to write output inside or equal to --v2-dir: {resolved_out}")
        out_dir = resolved_out

    if leakage_index_path is None:
        leakage_index_path = PROJECT_ROOT / "contracts" / "leakage_index.json"
    eval_prompt_hashes, eval_image_hashes, eval_ngram_index = load_leakage_index(leakage_index_path)

    seen_ids: set[str] = set()
    seen_pt: set[str] = set()

    tasks_report: dict[str, Any] = {}
    total_input = 0
    total_kept = 0
    total_dropped = 0
    total_v2_added = 0
    total_validation_errors = 0
    total_leakage_errors = 0
    overall_rule_counts: Counter[str] = Counter()
    output_files: dict[str, Any] = {}
    images_copied = 0
    image_reference_count = 0
    unique_image_sha256s: set[str] = set()
    sha_cache: dict[Path, str] = {}

    for task in TASKS:
        v1_path = v1_dir / f"{task}.jsonl"
        if not v1_path.exists():
            tasks_report[task] = {
                "present_in_v1": False,
                "present_in_v2": bool(v2_dir and (v2_dir / f"{task}.jsonl").exists()),
                "input_count": 0,
                "kept_count": 0,
                "dropped_count": 0,
            }
            continue

        kept_v1, v1_stats = _clean_task_records(
            task,
            v1_path,
            v1_dir,
            source_tag="v1",
            apply_clean_rules=True,
            drop_v1_arc_program=drop_v1_arc_program,
            eval_prompt_hashes=eval_prompt_hashes,
            eval_image_hashes=eval_image_hashes,
            eval_ngram_index=eval_ngram_index,
            seen_ids=seen_ids,
            seen_pt=seen_pt,
        )
        total_input += v1_stats["input_count"]
        total_dropped += v1_stats["dropped_count"]
        total_validation_errors += len(v1_stats["validation_errors"])
        total_leakage_errors += len(v1_stats["leakage_errors"])
        overall_rule_counts.update(v1_stats["dropped_rule_counts"])

        merged_records: list[tuple[str, Path, dict[str, Any]]] = [("v1", v1_dir, rec) for rec in kept_v1]
        v2_stats: dict[str, Any] | None = None
        if v2_dir is not None:
            v2_path = v2_dir / f"{task}.jsonl"
            if v2_path.exists():
                kept_v2, v2_stats = _clean_task_records(
                    task,
                    v2_path,
                    v2_dir,
                    source_tag="v2",
                    apply_clean_rules=True,
                    drop_v1_arc_program=False,
                    eval_prompt_hashes=eval_prompt_hashes,
                    eval_image_hashes=eval_image_hashes,
                    eval_ngram_index=eval_ngram_index,
                    seen_ids=seen_ids,
                    seen_pt=seen_pt,
                )
                total_input += v2_stats["input_count"]
                total_dropped += v2_stats["dropped_count"]
                total_v2_added += len(kept_v2)
                total_validation_errors += len(v2_stats["validation_errors"])
                total_leakage_errors += len(v2_stats["leakage_errors"])
                overall_rule_counts.update(v2_stats["dropped_rule_counts"])
                merged_records.extend(("v2", v2_dir, rec) for rec in kept_v2)

        total_kept += len(merged_records)

        if write_outputs and out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{task}.jsonl"
            with out_path.open("w", encoding="utf-8", newline="\n") as fh:
                for source_tag, src_root, rec in merged_records:
                    img_rel = str(rec.get("image", "")).strip()
                    if img_rel:
                        rel_target = _resolve_namespaced_image_target(img_rel, source_tag)
                        src_img = src_root / img_rel
                        dst_img = out_dir / rel_target
                        img_sha, newly_written = _copy_or_link_image(
                            src_img,
                            dst_img,
                            symlink=link_images,
                            sha_cache=sha_cache,
                        )
                        rec = dict(rec, image=rel_target.as_posix())
                        image_reference_count += 1
                        unique_image_sha256s.add(img_sha)
                        if newly_written:
                            images_copied += 1
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            output_files[f"{task}.jsonl"] = {
                "count": len(merged_records),
                "sha256": sha256_file(out_path),
            }

        task_entry: dict[str, Any] = {
            "present_in_v1": True,
            "present_in_v2": v2_stats is not None,
            "v1": v1_stats,
            "kept_total": len(merged_records),
        }
        if v2_stats is not None:
            task_entry["v2"] = v2_stats
        if f"{task}.jsonl" in output_files:
            task_entry["output"] = output_files[f"{task}.jsonl"]
        tasks_report[task] = task_entry

    return {
        "mode": "write" if write_outputs else "dry_run",
        "v1_dir": str(v1_dir),
        "v2_dir": str(v2_dir) if v2_dir is not None else None,
        "out_dir": str(out_dir) if (write_outputs and out_dir is not None) else None,
        "leakage_index": str(leakage_index_path),
        "summary": {
            "total_input": total_input,
            "total_kept": total_kept,
            "total_dropped": total_dropped,
            "v2_kept_added": total_v2_added,
            "dropped_rule_counts": dict(sorted(overall_rule_counts.items())),
            "validation_error_count": total_validation_errors,
            "leakage_error_count": total_leakage_errors,
            "images_copied": images_copied if write_outputs else 0,
            "image_reference_count": image_reference_count if write_outputs else 0,
            "unique_image_sha256_count": len(unique_image_sha256s) if write_outputs else 0,
        },
        "tasks": tasks_report,
        "output_files": output_files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean V1 dataset and optionally merge validated V2.")
    parser.add_argument("--v1-dir", type=Path, required=True, help="Path to V1 dataset directory")
    parser.add_argument("--v2-dir", type=Path, default=None, help="Optional path to V2 dataset directory")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (omit for dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="Report only; never write dataset files")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON audit report path")
    parser.add_argument(
        "--leakage-index",
        type=Path,
        default=PROJECT_ROOT / "contracts" / "leakage_index.json",
        help="Path to contracts/leakage_index.json",
    )
    parser.add_argument("--link-images", action="store_true", help="Symlink images instead of copying")
    parser.add_argument(
        "--drop-v1-arc-program",
        action="store_true",
        default=False,
        help="Drop V1 ARC [PROGRAM] rows (replaced by V2 ARC [PROGRAM]) while preserving V1 [GRID] and all V2 rows",
    )
    args = parser.parse_args(argv)

    report = clean_and_merge(
        args.v1_dir,
        v2_dir=args.v2_dir,
        out_dir=args.out_dir,
        dry_run=args.dry_run,
        leakage_index_path=args.leakage_index,
        link_images=args.link_images,
        drop_v1_arc_program=args.drop_v1_arc_program,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")

    print(
        json.dumps(
            {
                "mode": report["mode"],
                "summary": report["summary"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
