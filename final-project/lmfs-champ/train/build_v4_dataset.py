"""Build W10 from the pinned W9 mix, poem protection rows and the V4 harvest.

Only aggregate counts leave the audit. No evaluation answers are emitted.
The original releases, replay data and harvest are read-only inputs.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contracts import validate_dataset as vd
from contracts.build_split_manifest import source_paths
from data_factory import build_bank52_hashes as bank
from data_factory.audit_v4_harvest import check_file_leakage
from train import build_v3_dataset as v3

SEED = 20261223
EXPECTED = {
    "v4_arc_prog.jsonl": (596, "arc", {"[PROGRAM]"}),
    "v4_arc_grid.jsonl": (296, "arc", {"[GRID]"}),
    "v4_riddle.jsonl": (550, "riddle", {"[RIDDLE]"}),
    "v4_math_diagrams.jsonl": (1164, "math", {"[MATH]", "[CALC]", "[CHOICE]"}),
    "v4_picture_rebus.jsonl": (203, "picture", {"[PICTURE]"}),
}
REPLAY = {
    "poem": 950, "cast": 800, "code": 700, "math": 350,
    "picture": 375, "riddle": 275, "arc": 300, "object": 1050,
}
PINNED = {
    "w9_v3/v3_train.jsonl": "80332bfca679ba69e9c674a14f62a4d8b1683e9e90078d619c382beac7f8fcac",
    "v3_raw/poem_protect.jsonl": "ad6aec8f9a5f412077266be34ed35581f74843e5ec7fb7723fdc16bd4b818d83",
    "v4_raw/bank52_exclusion_hashes.json": "001f64aa124ab63c575468adab94e92368c56f61ee6e36f6074cb16482b116fa",
}
BUCKETS = ("exact_prompts", "arc_grids", "riddle_prompts", "riddle_answers",
           "picture_prompts", "picture_answers", "math_prompts")


def exclusions(*indexes):
    combined = {k: set() for k in BUCKETS}
    for idx in indexes:
        if (idx["n_banks"], idx["total_cards"]) != (52, 832):
            raise ValueError("Incomplete bank index")
        for k in BUCKETS:
            if not isinstance(idx[k], list) or not idx[k]:
                raise ValueError(f"Empty bank bucket {k}")
            combined[k].update(idx[k])
    return combined


def hit(row, excl):
    body = vd.prompt_body(row["prompt"])
    if bank.sha256_norm(body) in excl["exact_prompts"]:
        return True
    if row["kind"] == "riddle" and bank.extract_riddle_question_core(body) in excl["riddle_prompts"]:
        return True
    if row["kind"] in ("riddle", "picture"):
        aliases = bank.split_picture_aliases(row["target"])
        if set(aliases) & excl[row["kind"] + "_answers"]:
            return True
    return bool(check_file_leakage("", [row], excl)["bank52_leakage_hits"])


def normalize_replay(row):
    # W9 used target_name. Also provide the contract's canonical entity fields.
    if row["kind"] == "object":
        meta = dict(row["meta"])
        if meta.get("target_name"):
            meta.setdefault("target_entity", meta["target_name"])
            meta.setdefault("target_aliases", meta.get("aliases", []))
        else:
            meta.setdefault("target_name", meta.get("target_entity", ""))
            meta.setdefault("aliases", meta.get("target_aliases", []))
        return dict(row, meta=meta)
    return row


def new_rows(raw):
    ids = set()
    images = {}
    rows = []
    for name, (count, kind, prefixes) in EXPECTED.items():
        batch = v3.load_jsonl(raw / name)
        if len(batch) != count or {r["prefix"] for r in batch} != prefixes:
            raise ValueError(f"Unexpected harvest in {name}")
        for row in batch:
            if row["kind"] != kind or not row["id"] or row["id"] in ids:
                raise ValueError(f"Bad harvest identity in {name}")
            ids.add(row["id"])
            rel = row["image"]
            if kind in ("math", "picture"):
                src = (raw / rel).resolve()
                if not src.is_relative_to((raw / "images/v4" / kind).resolve()):
                    raise ValueError("Image outside V4 namespace")
                if rel not in images:
                    images[rel] = v3.file_sha256(src)
                if images[rel] != row["meta"]["image_sha256"]:
                    raise ValueError("Image digest mismatch")
            elif rel:
                raise ValueError("Unexpected image")
        rows.extend(batch)
    return rows, images


def build(datasets, out):
    if out.exists():
        raise FileExistsError(out)
    for name, sha in PINNED.items():
        if v3.file_sha256(datasets / name) != sha:
            raise ValueError(f"Input changed: {name}")
    raw, replay = datasets / "v4_raw", datasets / "w9_v3"
    banks, official = source_paths()
    ph, ih, ng = vd.load_eval_fingerprints(banks=banks, official=official)
    if not (ph and ih and ng):
        raise ValueError("Missing frozen evaluation fingerprints")
    excl = exclusions(json.loads((raw / "bank52_exclusion_hashes.json").read_text(encoding="utf8")),
                      bank.collect_exclusions(sorted(banks.glob("*/cards.json"))))
    fresh, imgs = new_rows(raw)
    print(f"V4 input: {len(fresh)} rows, {len(imgs)} images, {len(set(imgs.values()))} distinct", flush=True)
    rng = random.Random(SEED)
    protected = v3.load_jsonl(datasets / "v3_raw/poem_protect.jsonl")
    replay_rows = v3.load_jsonl(replay / "v3_train.jsonl")
    if len(protected) != 400 or len(replay_rows) != 12776:
        raise ValueError("Unexpected replay size")
    rng.shuffle(replay_rows)
    chosen, origins, skipped, accepted = [], {}, Counter(), Counter()
    seen_ids, seen_text, seen_images = set(), set(), set()

    def admit(row, pool, root):
        row = normalize_replay(row)
        if row["prefix"] == "[PICK]":
            skipped[pool + "/pick"] += 1
            return False
        if row["image"]:
            src = (root / row["image"]).resolve()
            if not src.is_relative_to(root.resolve() / "images") or not src.is_file():
                raise ValueError("Missing or unsafe image path")
            digest = v3.file_sha256(src)
        else:
            digest = ""
        key = (row["kind"], vd.norm_text(row["prompt"]), vd.norm_text(row["target"]))
        if key in seen_text or row["id"] in seen_ids:
            reason = "duplicate" if (*key, digest) in seen_images else "contract_text_or_id_duplicate"
            skipped[pool + "/" + reason] += 1
            return False
        if hit(row, excl):
            skipped[pool + "/" + row["kind"] + "_blacklist"] += 1
            return False
        issues = vd.validate_record(row, 1, root, ph, ng, set(), set(), eval_image_hashes=ih)
        if issues:
            if any("LEAKAGE" not in s for s in issues):
                raise ValueError(f"Invalid {pool} {row['kind']} record: {len(issues)} issues")
            skipped[pool + "/" + row["kind"] + "_frozen_overlap"] += 1
            return False
        seen_ids.add(row["id"])
        seen_text.add(key)
        seen_images.add((*key, digest))
        if row["image"]:
            if row["image"] in origins and origins[row["image"]][1] != digest:
                raise ValueError("Image namespace collision")
            origins[row["image"]] = (src, digest)
        chosen.append(row)
        accepted[pool] += 1
        return True

    for row in fresh:
        admit(row, "new", raw)
    boundary = len(chosen)
    quotas = Counter()
    for row in protected:
        if row["kind"] != "poem" or not admit(row, "poem_protect", datasets / "v3_raw"):
            raise ValueError("Poem protection pool did not pass")
        quotas["poem"] += 1
    for row in replay_rows:
        kind = row["kind"]
        if quotas[kind] < REPLAY[kind] and admit(row, "replay", replay):
            quotas[kind] += 1
    if quotas != REPLAY or {r["kind"] for r in chosen[:boundary]} != {"arc", "riddle", "math", "picture"}:
        raise ValueError(f"Quota shortfall: {dict(quotas)}")

    facts = ROOT / "experiments/object20"
    unseen = facts / "unseen_targets_48.json"
    v3.assert_unseen_target_sets_disjoint(v3.get_unseen_12_primary_set(), v3.load_object_primary_names(unseen))
    fps = v3.load_bank_fingerprints(banks)
    fps["image_sha256"].update(ih)  # evaluation cards also have inline data URLs
    try:
        leakage = v3.audit_leakage(
            chosen[:boundary], chosen[boundary:], bank_fps=fps,
            object_train_targets=v3.load_object_target_set(facts / "object_facts_train.json"),
            unseen_12_targets=v3.get_unseen_12_target_set(), unseen_48_targets=v3.load_object_target_set(unseen),
            v3_root=raw, replay_root=replay)
    except ValueError:
        raise ValueError("V3 leakage audit rejected the mix") from None
    final_hits = sum(hit(r, excl) for r in chosen)
    if final_hits or leakage["total_hits"]:
        raise ValueError("Final exclusion check failed")
    report = dict(seed=SEED, total_rows=len(chosen), new_input=len(fresh),
                  image_files=len(imgs), distinct_image_digests=len(set(imgs.values())),
                  admitted=dict(accepted), rejected=dict(skipped), replay=dict(quotas),
                  kind=dict(Counter(r["kind"] for r in chosen)), prefix=dict(Counter(r["prefix"] for r in chosen)),
                  new_kind=dict(Counter(r["kind"] for r in chosen[:boundary])),
                  bank52_leakage_hits=final_hits, leakage_audit=leakage,
                  frozen_index_counts=[len(ph), len(ih), len(ng)], pinned=PINNED,
                  raw_sha256={name: v3.file_sha256(raw / name) for name in EXPECTED})
    rng.shuffle(chosen)
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "staging"
        stage.mkdir()
        for rel, (src, digest) in origins.items():
            dest = stage / rel
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dest)
            if v3.file_sha256(dest) != digest:
                raise ValueError("Image copy mismatch")
        train = stage / "v4_train.jsonl"
        train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen),
                         encoding="utf8", newline="\n")
        report["dataset_sha256"] = v3.file_sha256(train)
        (stage / "v4_audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        stage.rename(out)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(build(args.datasets, args.out), indent=2))
