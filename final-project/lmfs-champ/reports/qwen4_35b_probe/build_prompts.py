#!/usr/bin/env python3
"""Build Dev-28 text-4 prompt list (arc, poem, riddle, code) with ZERO references."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"d:\Workspace\lmfs\lmfs-champ")
BANKS = Path(r"d:\Workspace\lmfs\final-bench\full\benchmark\banks")
MANIFEST = ROOT / "contracts" / "split_manifest.json"
OUT = ROOT / "reports" / "qwen4_35b_probe" / "dev28_text_prompts.json"
TARGET_KINDS = ("arc", "poem", "riddle", "code")


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dev_ids = manifest["splits"]["dev"]
    calib_ids = set(manifest["splits"]["calib"])
    holdout_ids = set(manifest["splits"]["locked_holdout"])
    assert len(dev_ids) == 28 and len(set(dev_ids)) == 28
    assert not (set(dev_ids) & (calib_ids | holdout_ids))

    items = []
    for bank in dev_ids:
        assert bank not in calib_ids and bank not in holdout_ids
        cards_path = BANKS / bank / "cards.json"
        cards = json.loads(cards_path.read_text(encoding="utf-8"))
        for pos, card in enumerate(cards, 1):
            kind = card["kind"]
            if kind in TARGET_KINDS:
                items.append({
                    "id": f"bank-{bank}-{pos:02d}",
                    "kind": kind,
                    "prompt": card["prompt"],
                })

    counts = Counter(x["kind"] for x in items)
    unique_ids = {x["id"] for x in items}
    assert len(items) == 224, f"Expected 224, got {len(items)}"
    assert len(unique_ids) == 224, f"Duplicate IDs detected"
    for k in TARGET_KINDS:
        assert counts[k] == 56, f"Expected 56 for {k}, got {counts[k]}"
    # Double check NO reference keys leaked
    for x in items:
        assert set(x.keys()) == {"id", "kind", "prompt"}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(items)} prompts to {OUT}")
    print(f"Counts: {dict(counts)}")
    print(f"Overlap with calib/holdout: 0")


if __name__ == "__main__":
    main()
