"""Rebuild w partitions using the frozen V4 scores and cleaned views."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import rankdata


def pick(order, sizes, tokens):
    cumulative = np.cumsum(sizes[order])
    if len(order) == 0 or cumulative[-1] < tokens:
        raise ValueError(f"Insufficient candidates for {tokens} tokens")
    return order[: np.searchsorted(cumulative, tokens) + 1]


def select(part, cache, rows, views, old, new, ranking, embeddings):
    sizes = rows["size"]
    fraction = views["size"] / np.maximum(1, sizes)
    quality = 0.5 * (old["pct"] + new["pct"])
    # Preserve context for tutorials, forums, reviews and narratives.
    retain = (fraction < 0.48) & np.isin(new["fmt"], [3, 4, 5, 8]) & (quality > 0.55)
    strict = (views["size"] >= 90) & ~retain
    sizes = np.where(strict, views["size"], sizes)
    hashes = np.where(strict, views["hash"], rows["hash"])
    ids = np.flatnonzero(old["safe"] & new["safe"] & (strict | retain) & (sizes >= 90))
    _, unique = np.unique(hashes[ids], return_index=True)
    ids = ids[unique]
    # The original within-format ranking precedes the overlap filter.
    rank = np.zeros(len(rows))
    for category in np.unique(new["fmt"]):
        group = ids[new["fmt"][ids] == category]
        rank[group] = rankdata(ranking[group]) / (1 + len(group))
    base_score = 0.58 * quality + 0.25 * rank + 0.12 * np.clip(fraction, 0, 1) + 0.05 * np.minimum(1, sizes / 400)
    # Reuse the same validation exclusion mask and classifier logits as the run.
    with np.load(cache / f"odds-{part}.npz") as archive:
        good = archive["good"]
    logits = np.load(cache / f"linear-{part}.npy")
    if good.shape != sizes.shape or logits.shape != sizes.shape:
        raise ValueError("Feature alignment mismatch")
    ids = ids[good[ids]]
    if np.any(rows["part"][ids] < 5):
        raise ValueError("Holdout host in training data")
    relevance = np.zeros(len(rows))
    relevance[ids] = rankdata(logits[ids]) / len(ids)
    preference = embeddings.astype("f") @ np.load(cache / "teacher.npy")
    teacher = 0.4 * base_score + 0.6 * rankdata(preference) / len(preference)
    noise = np.random.default_rng(959 + part).gumbel(size=len(rows))
    order = ids[np.argsort(-(relevance[ids] + 0.01 * noise[ids]))]
    core = pick(order, sizes, 75_000_000)
    priority = 0.68 * relevance[core] + 0.32 * teacher[core]
    extra = pick(core[np.argsort(-priority)], sizes, 15_000_000)
    return np.random.default_rng(1200 + part).permutation(np.r_[core, extra]), strict


def build(cache, output, parts):
    base = cache.parent
    shards = np.load(base / "final-all/shard.npy", mmap_mode="r")
    index = np.load(base / "final-all/index.npy", mmap_mode="r")
    other = np.load(base / "final-new/index.npy", mmap_mode="r")
    unique, offsets, counts = np.unique(shards, return_index=True, return_counts=True)
    if not np.array_equal(unique, np.arange(1996)):
        raise ValueError("Expected 1996 WET shards")
    order = np.random.default_rng(122336).permutation(unique)
    features = []
    for folder in ("final-all", "final-new"):
        with np.load(base / folder / "features.npz") as archive:
            features.append({k: archive[k] for k in ("safe", "fmt", "pct")})
    output.mkdir(exist_ok=True, parents=True)
    for part in parts:
        dest = output / f"set{part}"
        if dest.exists():
            raise FileExistsError(dest)
        keys = order[part * 50 : (part + 1) * 50]
        ix = np.concatenate([np.arange(offsets[k], offsets[k] + counts[k]) for k in keys])
        rows = index[ix]
        if not np.array_equal(rows["id"], other["id"][ix]) or not np.array_equal(
            shards[ix], np.repeat(keys, counts[keys])
        ):
            raise ValueError("Shard or document order mismatch")
        views = np.concatenate([np.load(cache / "views" / f"{k:04}.npy") for k in keys])
        ranking = np.concatenate([np.load(base / "rank100full" / f"{k:04}.npz")["score"][:, 32] for k in keys])
        embeddings = np.concatenate([np.load(base / "score400full" / f"{k:04}.npz")["embedding"] for k in keys])
        old, new = ({k: v[ix] for k, v in table.items()} for table in features)
        selected, strict = select(part, cache, rows, views, old, new, ranking, embeddings)
        inputs = [
            {k: np.memmap(folder / f"{k:04}.bin", mode="r", dtype="<u2") for k in keys}
            for folder in (base / "bins39", cache / "views")
        ]
        with TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / dest.name
            stage.mkdir()
            data_path = stage / "w.bin"
            with data_path.open("wb") as f:
                for i in selected:
                    record = views[i] if strict[i] else rows[i]
                    start = int(record["start"])
                    source = inputs[int(strict[i])][shards[ix[i]]]
                    f.write(source[start : start + int(record["size"])].tobytes())
            with data_path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            meta = {
                "recipe": "w",
                "part": part,
                "docs": len(selected),
                "tokens": data_path.stat().st_size // 2,
                "sha256": digest,
            }
            np.save(stage / "w.ids.npy", ix[selected])
            (stage / "w.json").write_text(json.dumps(meta) + "\n")
            stage.rename(dest)
        print(part, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--part", type=int, choices=range(40))
    args = parser.parse_args()
    build(args.cache.resolve(), args.output, range(40) if args.part is None else [args.part])
