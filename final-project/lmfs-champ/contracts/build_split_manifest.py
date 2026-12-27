"""Freeze benchmark membership and generate an ID-only cross-split audit."""
from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

try:
    from . import prompt_protocol as protocol
except ImportError:
    import prompt_protocol as protocol

SEED = 20261221
HERE = Path(__file__).resolve().parent
SPLIT_COUNTS = {"dev": 28, "calib": 12, "locked_holdout": 12}
KINDS = sorted(protocol.VALID_KINDS)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def norm_text(s: str) -> str:
    return "".join(s.split()).casefold()


def char_ngrams(s: str, n: int = 24) -> set[str]:
    clean = norm_text(s)
    return {clean[i:i+n] for i in range(len(clean)-n+1)} if len(clean) >= n else set()


def image_hash(image: str) -> str:
    return sha256_bytes(base64.b64decode(image.split(",", 1)[1], validate=True)) if image else ""


def source_paths():
    project = HERE.parent
    for banks, official in [
        (project / "benchmark/banks", project / "dev_questions/cards.json"),
        (project.parent / "final-bench/full/benchmark/banks", project.parent / "final-project-arena/dev_questions/cards.json"),
    ]:
        if banks.is_dir() and official.is_file():
            return banks, official
    raise FileNotFoundError("Cannot locate benchmark banks and official dev cards")


def read_cards(path: Path, digest: str | None = None):
    raw = path.read_bytes()
    if digest is not None and sha256_bytes(raw) != digest:
        raise ValueError(f"Frozen source SHA256 mismatch: {path.name} in {path.parent.name}")
    return json.loads(raw)


def load_groups(manifest, banks, official):
    groups = {}
    seen = set()
    first_digest = sha256_bytes((banks / "01/cards.json").read_bytes())
    hashes = manifest["bank_sha256"]
    if first_digest != hashes["01"] and "remote_bank_sha256" in manifest:
        hashes = manifest["remote_bank_sha256"]
    for split, count in SPLIT_COUNTS.items():
        ids = manifest["splits"][split]
        if len(ids) != count or len(set(ids)) != count or seen.intersection(ids):
            raise ValueError("Invalid frozen split membership")
        seen.update(ids)
        group = []
        for bank_id in ids:
            if bank_id not in {f"{n:02d}" for n in range(1, 53)}:
                raise ValueError("Invalid bank ID")
            cards = read_cards(banks / bank_id / "cards.json", hashes[bank_id])
            if Counter(c["kind"] for c in cards) != dict.fromkeys(KINDS, 2):
                raise ValueError(f"Unexpected bank structure: {bank_id}")
            group.extend((f"bank-{bank_id}-{i:02d}", c) for i,c in enumerate(cards,1))
        groups[split] = group
    if len(seen) != 52:
        raise ValueError("Expected 52 frozen banks")
    cards = read_cards(official, manifest["official_dev_cards_sha256"])
    if len(cards) != 18:
        raise ValueError("Expected 18 official cards")
    groups["official_dev"] = [(f"official-dev-{i:02d}", c) for i,c in enumerate(cards, 1)]
    return groups


def prompt_variants(card):
    p, h, k = card["prompt"], card.get("hint", ""), card["kind"]
    variants = {p}
    if h:
        variants.update((h, p + "\n" + h))
    if k == "arc":
        variants.update((protocol.build_arc_grid_prompt(p), protocol.build_arc_program_prompt(p)))
    if k == "poem":
        for text in (p,h):
            if text:
                variants.add(protocol.build_poem_prompt(text))
                variants.add("\n".join(protocol.extract_poem_skeleton(text).body_lines))
    if k == "cast":
        variants.add(protocol.build_cast_prompt(p))
        variants.add(protocol.build_pick_prompt(p))
    if k == "math" and h:
        variants.add(protocol.build_math_choice_prompt(p, h))
    return variants


def fingerprint(text):
    return sha256_bytes(norm_text(text).encode("utf8"))


def audit(groups):
    # Prompt-only matches include shared templates. A full question match includes
    # image content and, for object, the hidden target identity.
    prepared = {
        name: [(i,c["kind"],norm_text(c["prompt"]),image_hash(c.get("image","")),
                fingerprint(c["reference"]),char_ngrams(c["prompt"])) for i,c in cards]
        for name,cards in groups.items()
    }
    comparisons = {}
    for left,right in itertools.combinations(groups,2):
        by_kind = {k: {"exact_question_pairs": [], "exact_prompt_pairs": [], "exact_image_pairs": [],
                       "high_similarity_pairs": []} for k in KINDS}
        for a,b in itertools.product(prepared[left],prepared[right]):
            ia,ka,pa,ima,ra,na = a
            ib,kb,pb,imb,rb,nb = b
            if ka != kb:
                continue
            r = by_kind[ka]
            pair = [ia,ib]
            if ima and ima == imb:
                r["exact_image_pairs"].append(pair)
            if pa == pb:
                r["exact_prompt_pairs"].append(pair)
                if ima == imb and (ka != "object" or ra == rb):
                    r["exact_question_pairs"].append(pair)
            elif len(na) >= 8 and len(nb) >= 8:
                score = len(na & nb) / min(len(na),len(nb))
                if score >= .80:
                    r["high_similarity_pairs"].append(pair)
        comparisons[f"{left}_vs_{right}"] = {
            k: {name: {"count":len(pairs), "ids":pairs} for name,pairs in r.items()}
            for k,r in by_kind.items()
        }
    return {"version":1, "seed":SEED,"counts":{k:len(v) for k,v in groups.items()},
            "method":{"exact_question":"normalized prompt plus identical decoded image bytes (including absence); object also requires reference hash",
                      "exact_prompt":"casefold and remove whitespace; shared templates may match",
                      "exact_image":"SHA256 of decoded image bytes",
                      "high_similarity":"non-identical normalized prompts, same kind, character 24-gram containment >= 0.80, >=8 grams each; template similarity is only a candidate",
                      "unit":"unordered cross-group question pairs, IDs only"},
            "comparisons":comparisons}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--banks",type=Path)
    parser.add_argument("--official",type=Path)
    parser.add_argument("--out",type=Path,default=HERE/"split_manifest.json")
    parser.add_argument("--audit-out",type=Path,default=HERE.parent/"reports/split_overlap_audit.json")
    args = parser.parse_args()
    if (args.banks is None) != (args.official is None):
        parser.error("--banks and --official must be supplied together")
    banks,official = (args.banks,args.official) if args.banks and args.official else source_paths()
    ids = sorted(p.parent.name for p in banks.glob("*/cards.json"))
    if ids != [f"{n:02d}" for n in range(1,53)]:
        raise ValueError("Expected banks 01 through 52")
    shuffled = ids[:]
    random.Random(SEED).shuffle(shuffled)
    splits = {"dev": sorted(shuffled[:28]), "calib": sorted(shuffled[28:40]), "locked_holdout": sorted(shuffled[40:])}
    manifest = {"version":2,"seed":SEED,"total_banks":52,"counts":SPLIT_COUNTS,"splits":splits,
                "policy":{"dev_auto_eval_allowed":True,"calib_only_for_threshold_fitting":True,"locked_holdout_one_shot_only":True},
                "bank_sha256":{i:sha256_bytes((banks/i/"cards.json").read_bytes()) for i in ids},
                "official_dev_cards_sha256":sha256_bytes(official.read_bytes()),
                "paths":{"remote":{"banks":"benchmark/banks","official":"dev_questions/cards.json"},
                         "local":{"banks":"final-bench/full/benchmark/banks","official":"final-project-arena/dev_questions/cards.json"}}}
    source = "local"
    if args.out.exists():
        old = json.loads(args.out.read_text(encoding="utf8"))
        if old.get("version") == 2:
            hashes = manifest["bank_sha256"]
            if old.get("splits") != splits or old.get("official_dev_cards_sha256") != manifest["official_dev_cards_sha256"]:
                raise ValueError("Frozen manifest membership or official dev hash changed")
            if hashes != old.get("bank_sha256"):
                if hashes != old.get("remote_bank_sha256"):
                    raise ValueError("Benchmark differs from both frozen snapshots; use a new manifest path")
                source = "remote"
            manifest = old
    groups = load_groups(manifest,banks,official)
    report = audit(groups)
    if args.audit_out.exists():
        existing = json.loads(args.audit_out.read_text(encoding="utf8"))
        if "local_snapshot" in existing and "remote_bank_sha256" in manifest:
            if source == "local":
                existing["local_snapshot"] = report
                report = existing
            else:
                report["source"] = "target5090 benchmark/banks"
                report["local_snapshot"] = existing["local_snapshot"]
                report["snapshot_hash_mismatched_banks"] = sum(
                    manifest["bank_sha256"][i] != manifest["remote_bank_sha256"][i] for i in ids
                )
    for path,data in [(args.out,manifest),(args.audit_out,report)]:
        path.parent.mkdir(parents=True,exist_ok=True)
        if path == args.out and path.exists() and json.loads(path.read_text(encoding="utf8")) == data:
            continue  # Keep the byte hash binding the leakage index, including line endings.
        path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(report["counts"]))


if __name__ == "__main__":
    main()
