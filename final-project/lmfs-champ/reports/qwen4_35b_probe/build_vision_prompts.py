#!/usr/bin/env python3
"""Build Dev-28 Vision-3 + cast_full control prompt list (224 items) with ZERO references."""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"d:\Workspace\lmfs\lmfs-champ")
sys.path.insert(0, str(ROOT))

from eval.eval_dev import cast_mask

BANKS = Path(r"d:\Workspace\lmfs\final-bench\full\benchmark\banks")
MANIFEST = ROOT / "contracts" / "split_manifest.json"
OUT_DIR = ROOT / "reports" / "qwen4_35b_probe"
OUT_JSON = OUT_DIR / "dev28_vision_prompts.json"
OUT_GZ = OUT_DIR / "dev28_vision_prompts.json.gz"
OUT_SMOKE = OUT_DIR / "smoke_picture_card.json"


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dev_ids = manifest["splits"]["dev"]
    calib_ids = set(manifest["splits"]["calib"])
    holdout_ids = set(manifest["splits"]["locked_holdout"])
    assert len(dev_ids) == 28 and len(set(dev_ids)) == 28
    assert not (set(dev_ids) & (calib_ids | holdout_ids))

    items = []
    mime_counts = Counter()

    for bank in dev_ids:
        assert bank not in calib_ids and bank not in holdout_ids
        cards_path = BANKS / bank / "cards.json"
        cards = json.loads(cards_path.read_text(encoding="utf-8"))
        for pos, card in enumerate(cards, 1):
            kind = card["kind"]
            if kind not in ("math", "picture", "cast"):
                continue
            q_id = f"bank-{bank}-{pos:02d}"
            img = card.get("image") or ""
            assert img.startswith("data:image/"), f"Unexpected image format for {q_id}: {img[:40]}"
            mime = img.split(";", 1)[0]
            mime_counts[mime] += 1

            if kind in ("math", "picture"):
                items.append({
                    "id": q_id,
                    "kind": kind,
                    "prompt": card["prompt"],
                    "image_data_url": img,
                })
            elif kind == "cast":
                masked_url, tiles, _ = cast_mask(q_id, img)
                items.append({
                    "id": q_id,
                    "kind": "cast",
                    "prompt": card["prompt"],
                    "image_data_url": masked_url,
                    "mask_tiles": tiles,
                })
                items.append({
                    "id": f"{q_id}#full",
                    "kind": "cast_full",
                    "prompt": card["prompt"],
                    "image_data_url": img,
                })

    counts = Counter(x["kind"] for x in items)
    unique_ids = {x["id"] for x in items}
    assert len(items) == 224, f"Expected 224, got {len(items)}"
    assert len(unique_ids) == 224, "Duplicate IDs detected"
    for k in ("math", "picture", "cast", "cast_full"):
        assert counts[k] == 56, f"Expected 56 for {k}, got {counts[k]}"

    # Verify ZERO reference keys and ZERO calib/holdout IDs
    for x in items:
        assert "reference" not in x
        assert "answer" not in x
        bank_id = x["id"].split("-")[1]
        assert bank_id in set(dev_ids)
        assert bank_id not in calib_ids and bank_id not in holdout_ids

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_bytes = (json.dumps(items, ensure_ascii=False) + "\n").encode("utf-8")
    OUT_JSON.write_bytes(raw_bytes)
    with gzip.open(OUT_GZ, "wb", compresslevel=6) as gz:
        gz.write(raw_bytes)

    first_pic = next(x for x in items if x["kind"] == "picture")
    OUT_SMOKE.write_text(json.dumps(first_pic, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote {len(items)} items to {OUT_JSON} ({len(raw_bytes)/1024/1024:.2f} MB)")
    print(f"Wrote gzipped copy to {OUT_GZ} ({OUT_GZ.stat().st_size/1024/1024:.2f} MB)")
    print(f"Wrote smoke picture card {first_pic['id']} to {OUT_SMOKE}")
    print(f"Counts: {dict(counts)}")
    print(f"Source MIME counts: {dict(mime_counts)}")
    print("Overlap with calib/holdout: 0")


if __name__ == "__main__":
    main()
