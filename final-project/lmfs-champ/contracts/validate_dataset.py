"""Automated dataset admission gate (anti-skew, anti-leakage, 1:1 sandbox verifier).

Usage:
    python contracts/validate_dataset.py --input datasets/v1/code.jsonl [--dataset-root datasets/v1] [--check-sandbox]
"""
from __future__ import annotations

import argparse
import base64
import io
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from contracts.prompt_protocol import (  # noqa: E402
    ANSWER_TRIGGER,
    DISCRIMINATIVE_LABELS,
    CAST_LABELS,
    MATH_CHOICE_LABELS,
    PICK_LABELS,
    VALID_KINDS,
    VALID_PREFIX_VALUES,
    compact_to_grid,
    extract_poem_skeleton,
    normalize_numeric_answer,
    parse_cast_candidates,
    reconstruct_poem,
)

from contracts.build_split_manifest import (  # noqa: E402
    char_ngrams, fingerprint, load_groups, prompt_variants, source_paths,
)


def norm_text(s: str) -> str:
    return " ".join(s.strip().split()).lower()


def prompt_body(prompt: str) -> str:
    for prefix in VALID_PREFIX_VALUES:
        if prompt.startswith(prefix):
            prompt = prompt[len(prefix):].strip()
            break
    return prompt.removesuffix(ANSWER_TRIGGER).strip()


def pixel_hash(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as im:
        rgb = im.convert("RGB")
        return hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()


def hashed_ngrams(text: str) -> set[str]:
    return {hashlib.blake2b(gram.encode("utf8"), digest_size=8).hexdigest() for gram in char_ngrams(text)}


def normalize_entity(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def object_entity_hash(text: str) -> str:
    return hashlib.sha256(normalize_entity(text).encode("utf8")).hexdigest()


def object_private_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", prompt_body(text))
    text = re.sub(r"开局提示[：:]\s*目标属于[「『“\"]?[^」』”\"。\n]+[」』”\"]?\s*[。.]?", "", text)
    text = re.sub(r"20\s*问猜物。\s*裁判已选定一个目标。\s*双方轮流提一个可用是或否回答的问题\s*\(ask\)\s*，?\s*或直接猜一个名称\s*\(answer\)\s*[，,]\s*共用最多\s*20\s*轮。\s*中英文均可。", "", text)
    # NFKC maps Chinese commas to ASCII commas.
    text = re.sub(r"20\s*问猜物。\s*裁判已选定一个目标。\s*双方轮流提一个可用是或否回答的问题\s*\(ask\)\s*[,]?\s*或直接猜一个名称\s*\(answer\)\s*[,]\s*共用最多\s*20\s*轮。\s*中英文均可。", "", text)
    return text.strip()


def object_index_rows(groups):
    rows = []
    for cards in groups.values():
        for source_id, card in cards:
            if card["kind"] != "object":
                continue
            entities = {object_entity_hash(x) for x in card["reference"].split("。", 1)[0].split("/") if normalize_entity(x)}
            if not entities:
                raise ValueError(f"Missing object entity for {source_id}")
            rows.append((source_id, "object_entity", entities))
            for text in {card["prompt"], card.get("hint", ""), card["prompt"] + "\n" + card.get("hint", "")}:
                private = object_private_text(text)
                if private:
                    rows.append((source_id, "object_private_exact", {fingerprint(private)}))
                    ng = hashed_ngrams(private)
                    if len(ng) >= 8:
                        rows.append((source_id, "object_private", ng))
    return rows


def collect_eval_fingerprints(manifest_path: Path = THIS_DIR / "split_manifest.json",
                              banks: Path | None = None, official: Path | None = None):
    """Fail closed when any frozen source is absent or differs from its hash."""
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if banks is None or official is None:
        banks, official = source_paths()
    groups = load_groups(manifest, banks, official)
    prompt_hashes, image_hashes, ngram_index = set(), set(), []
    for cards in groups.values():
        for source_id, card in cards:
            kind = card["kind"]
            for variant in prompt_variants(card):
                body = prompt_body(variant)
                prompt_hashes.add(fingerprint(body))
                ng = hashed_ngrams(body)
                if len(ng) >= 8:
                    ngram_index.append((source_id, kind, ng))
            if card.get("image"):
                data = base64.b64decode(card["image"].split(",",1)[1], validate=True)
                image_hashes.add(hashlib.sha256(data).hexdigest())
                image_hashes.add(pixel_hash(data))
    return prompt_hashes, image_hashes, ngram_index


def export_fingerprints(manifest_path: Path = THIS_DIR / "split_manifest.json"):
    prompt_hashes, image_hashes, ngrams = collect_eval_fingerprints(manifest_path)
    return {"manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "prompt_hashes": sorted(prompt_hashes),
            "image_hashes": sorted(image_hashes),
            "ngram_index": [[i,k,sorted(ng)] for i,k,ng in ngrams]}


def load_eval_fingerprints(manifest_path: Path = THIS_DIR / "split_manifest.json",
                           banks: Path | None = None, official: Path | None = None):
    prompt_hashes, image_hashes, ngrams = collect_eval_fingerprints(manifest_path,banks,official)
    # Both workstation and public-server snapshot fingerprints are frozen.
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if "remote_bank_sha256" in manifest:
        index_path = manifest_path.with_name("leakage_index.json")
        index = json.loads(index_path.read_text(encoding="utf8"))
        if index.get("version") != 3 or index.get("manifest_sha256") != hashlib.sha256(manifest_path.read_bytes()).hexdigest() or set(index.get("sources", [])) != {"local","remote"} or not index.get("object_index"):
            raise ValueError("Missing or stale cross-version leakage index")
        prompt_hashes.update(index["prompt_hashes"])
        image_hashes.update(index["image_hashes"])
        ngrams.extend((i,k,set(ng)) for i,k,ng in index["ngram_index"])
        ngrams.extend((i,k,set(ng)) for i,k,ng in index["object_index"])
    unique = {(i,k,frozenset(ng)) for i,k,ng in ngrams}
    return prompt_hashes,image_hashes,[(i,k,ng) for i,k,ng in sorted(unique,key=lambda row: (row[0],row[1],sorted(row[2])))]


def validate_record(
    rec: dict[str, Any],
    line_no: int,
    dataset_root: Path,
    eval_prompt_hashes: set[str],
    eval_ngram_index: list[tuple[str, str, set[str]]],
    seen_ids: set[str],
    seen_prompt_targets: set[str],
    check_sandbox: bool = False,
    eval_image_hashes: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(rec, dict):
        return [f"L{line_no}: record must be an object"]
    req_fields = ("id", "kind", "prefix", "image", "prompt", "target")
    for field in req_fields:
        if field not in rec:
            errors.append(f"L{line_no}: missing required field '{field}'")
    if errors:
        return errors

    if any(not isinstance(rec[field], str) for field in req_fields):
        return [f"L{line_no}: required fields must be strings"]
    rid = str(rec["id"]).strip()
    kind = str(rec["kind"]).strip()
    prefix = str(rec["prefix"]).strip()
    image_rel = str(rec["image"]).strip()
    prompt = str(rec["prompt"])
    target = str(rec["target"]).strip()
    if prefix in DISCRIMINATIVE_LABELS:
        if not prompt.endswith(ANSWER_TRIGGER):
            errors.append(f"L{line_no}: {prefix} prompt must end exactly with ANSWER_TRIGGER")
        if rec["target"] not in DISCRIMINATIVE_LABELS[prefix]:
            errors.append(f"L{line_no}: {prefix} target must be exactly one allowed character")

    if not rid or rid in seen_ids:
        errors.append(f"L{line_no}: empty or duplicate id={rid!r}")
    seen_ids.add(rid)

    if kind not in VALID_KINDS:
        errors.append(f"L{line_no}: invalid kind={kind!r}")
    if prefix not in VALID_PREFIX_VALUES:
        errors.append(f"L{line_no}: invalid prefix={prefix!r}")
    if not prompt.strip() or not prompt.startswith(prefix):
        errors.append(f"L{line_no}: prompt must start with prefix {prefix!r}")
    if not target:
        errors.append(f"L{line_no}: empty target")
    if "<think>" in target and prefix not in ("[CHECK]",):
        errors.append(f"L{line_no}: forbidden <think> tag inside direct target for {prefix}")

    # Internal exact duplicate check
    pt_hash = hashlib.sha256(f"{kind}|{norm_text(prompt)}|{norm_text(target)}".encode("utf-8")).hexdigest()
    if pt_hash in seen_prompt_targets:
        errors.append(f"L{line_no}: duplicate (kind, prompt, target)")
    seen_prompt_targets.add(pt_hash)

    # Anti-leakage check against official dev + 52 benchmark sets
    raw_body = prompt_body(prompt)
    body_hash = fingerprint(raw_body)
    if kind == "object":
        meta = rec.get("meta", {})
        meta = meta if isinstance(meta, dict) else {}
        entity = rec.get("target_entity", meta.get("target_entity"))
        aliases = rec.get("target_aliases", meta.get("target_aliases", []))
        if not isinstance(entity, str) or not normalize_entity(entity):
            errors.append(f"L{line_no}: object requires target_entity")
        elif not isinstance(aliases, list) or not all(isinstance(a, str) and normalize_entity(a) for a in aliases):
            errors.append(f"L{line_no}: object target_aliases must be a list of nonempty strings")
        else:
            entities = {object_entity_hash(x) for x in [entity, *aliases]}
            if any(entities & ref for _, k, ref in eval_ngram_index if k == "object_entity"):
                errors.append(f"L{line_no}: OBJECT ENTITY LEAKAGE against frozen evaluation cards")
        private = object_private_text(prompt)
        if private:
            ng = hashed_ngrams(private)
            for src_id, src_kind, ref_ng in eval_ngram_index:
                if (src_kind == "object_private_exact" and fingerprint(private) in ref_ng) or (src_kind == "object_private" and len(ng) >= 8 and len(ng & ref_ng) / min(len(ng), len(ref_ng)) >= .80):
                    errors.append(f"L{line_no}: OBJECT PRIVATE CLUE LEAKAGE vs {src_id}")
                    break
    elif body_hash in eval_prompt_hashes:
        errors.append(f"L{line_no}: EXACT LEAKAGE match against official dev or 52-set benchmark!")

    if kind in VALID_KINDS and kind != "object":
        ng = hashed_ngrams(raw_body)
        if len(ng) >= 8:
            for src_id, src_kind, ref_ng in eval_ngram_index:
                if src_kind != kind:
                    continue
                overlap = len(ng & ref_ng) / max(1, min(len(ng), len(ref_ng)))
                if overlap >= 0.80:
                    errors.append(f"L{line_no}: NEAR-DUPLICATE LEAKAGE ({overlap:.2f}) vs {src_id}")
                    break

    # Image checks for multimodal kinds
    if image_rel or (kind in ("cast", "picture", "math") and prefix != "[CALC]"):
        if not image_rel:
            errors.append(f"L{line_no}: multimodal kind={kind!r} missing image path")
        else:
            img_path = Path(image_rel) if Path(image_rel).is_absolute() else (dataset_root / image_rel)
            if not img_path.exists():
                errors.append(f"L{line_no}: image not found at {img_path}")
            else:
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                    data = img_path.read_bytes()
                    if eval_image_hashes and (hashlib.sha256(data).hexdigest() in eval_image_hashes or pixel_hash(data) in eval_image_hashes):
                        errors.append(f"L{line_no}: EXACT IMAGE LEAKAGE against frozen evaluation cards")
                except Exception as exc:
                    errors.append(f"L{line_no}: corrupt image {img_path}: {exc}")

    # Per-prefix target format verification
    if prefix == "[CAST]":
        if target not in CAST_LABELS:
            errors.append(f"L{line_no}: [CAST] target must be A-I, got {target!r}")
        try:
            if "候选名单" in raw_body:
                parse_cast_candidates(raw_body)
        except ValueError as exc:
            errors.append(f"L{line_no}: {exc}")
    elif prefix == "[PICK]":
        if target not in PICK_LABELS:
            errors.append(f"L{line_no}: [PICK] target must be 1-9, got {target!r}")
    elif prefix == "[CHOICE]":
        if target not in MATH_CHOICE_LABELS:
            errors.append(f"L{line_no}: [CHOICE] target must be A-D, got {target!r}")
    elif prefix == "[POEM]":
        try:
            skel = extract_poem_skeleton(raw_body)
            if skel.missing_count > 0:
                reconstruct_poem(raw_body, target)
        except ValueError as exc:
            errors.append(f"L{line_no}: [POEM] skeleton/length mismatch: {exc}")
    elif prefix == "[GRID]":
        try:
            compact_to_grid(target)
        except ValueError as exc:
            errors.append(f"L{line_no}: [GRID] invalid compact matrix: {exc}")
    elif prefix == "[MATH]":
        try:
            normalize_numeric_answer(target)
        except ValueError as exc:
            errors.append(f"L{line_no}: [MATH] non-numeric target: {exc}")
    elif prefix == "[CODE]":
        if target.startswith("```"):
            errors.append(f"L{line_no}: [CODE] target must not contain markdown fences")
        if check_sandbox:
            try:
                from harness.sandbox import check_ast_compliance, run_code_tests_sync

                ast_err = check_ast_compliance(target)
                if ast_err:
                    errors.append(f"L{line_no}: [CODE] AST guard failed: {ast_err}")
                tests = rec.get("meta", {}).get("tests", [])
                if tests and not ast_err:
                    res = run_code_tests_sync(target, tests)
                    if res["status"] != "done" or not all(c["passed"] for c in res.get("cases", [])):
                        errors.append(f"L{line_no}: [CODE] sandbox tests failed: {res}")
            except Exception as exc:
                errors.append(f"L{line_no}: [CODE] sandbox error: {exc}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate LMFS dataset JSONL against frozen contracts.")
    parser.add_argument("--input", type=Path, required=True, help="Path to JSONL file")
    parser.add_argument("--dataset-root", type=Path, default=None, help="Base dir for relative image paths")
    parser.add_argument("--check-sandbox", action="store_true", help="Run 1:1 checks.py AST + test sandbox on [CODE]")
    parser.add_argument("--max-errors", type=int, default=50)
    parser.add_argument("--manifest", type=Path, default=THIS_DIR / "split_manifest.json")
    parser.add_argument("--banks", type=Path)
    parser.add_argument("--official", type=Path)
    args = parser.parse_args()

    dataset_root = args.dataset_root or args.input.parent
    try:
        eval_prompt_hashes, eval_image_hashes, eval_ngram_index = load_eval_fingerprints(args.manifest, args.banks, args.official)
    except (OSError, ValueError, KeyError) as exc:
        print(f"FAILED: frozen evaluation sources unavailable or invalid: {exc}")
        return 1

    seen_ids: set[str] = set()
    seen_pt: set[str] = set()
    kind_counts: Counter[str] = Counter()
    prefix_counts: Counter[str] = Counter()
    all_errors: list[str] = []
    total = 0

    with args.input.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            total += 1
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                all_errors.append(f"L{line_no}: invalid JSON: {exc}")
                continue
            if not isinstance(rec, dict):
                all_errors.append(f"L{line_no}: record must be an object")
                continue
            kind_counts[str(rec.get("kind", ""))] += 1
            prefix_counts[str(rec.get("prefix", ""))] += 1
            errs = validate_record(
                rec, line_no, dataset_root, eval_prompt_hashes, eval_ngram_index,
                seen_ids, seen_pt, check_sandbox=args.check_sandbox, eval_image_hashes=eval_image_hashes,
            )
            all_errors.extend(errs)
            if len(all_errors) >= args.max_errors:
                break

    print(f"Scanned {total} records from {args.input}")
    print("Kinds:", dict(kind_counts))
    print("Prefixes:", dict(prefix_counts))
    if all_errors:
        print(f"FAILED with {len(all_errors)} error(s) (showing up to {args.max_errors}):")
        for err in all_errors[: args.max_errors]:
            print("  -", err)
        return 1
    print("PASSED: 0 errors, 0 benchmark leakage detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
