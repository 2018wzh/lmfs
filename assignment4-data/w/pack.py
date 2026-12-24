"""Reassemble the submitted w stream from the 40 archived selection parts."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np


def assemble(cache, stream):
    seen = {}
    repeated = set()
    digest = hashlib.sha256()
    documents = tokens = dropped = 0
    for part in np.random.default_rng(9001).permutation(40):
        folder = cache / f"set{part}"
        meta = json.loads((folder / "w.json").read_text())
        ids = np.load(folder / "w.ids.npy")
        raw = (folder / "w.bin").read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError(f"Corrupt part {part}")
        data = np.frombuffer(raw, dtype="<u2")
        ends = np.flatnonzero(data == 50256) + 1
        if not (len(ids) == len(ends) == meta["docs"] and len(data) == ends[-1] == meta["tokens"]):
            raise ValueError(f"Invalid document boundaries in part {part}")
        start = 0
        for doc_id, end in zip(ids, ends, strict=True):
            blob = raw[start * 2 : end * 2]
            start = end
            key = hashlib.sha256(blob).digest()
            if key in seen:
                # Only the selected copy of the same source record may appear twice.
                if seen[key] != doc_id or key in repeated:
                    dropped += 1
                    continue
                repeated.add(key)
            else:
                seen[key] = doc_id
            if stream is not None:
                stream.write(blob)
            digest.update(blob)
            documents += 1
            tokens += len(blob) // 2
        print(f"Part {part}: {tokens} tokens", flush=True)
    return {
        "sha256": digest.hexdigest(),
        "documents": documents,
        "tokens": tokens,
        "duplicates": dropped,
        "intentional_extra_documents": len(repeated),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, help="Omit to verify without writing a corpus")
    args = parser.parse_args()
    reference = json.loads(Path(__file__).with_name("result.json").read_text())["corpus"]
    expected = {**reference, **reference["checks"]}
    if args.output and args.output.exists():
        parser.error("Output already exists")
    with tempfile.TemporaryDirectory(dir=args.output.parent if args.output else None) as temp:
        path = Path(temp) / "w.tmp"
        if args.output:
            with path.open("wb") as stream:
                actual = assemble(args.cache, stream)
        else:
            actual = assemble(args.cache, None)
        if any(expected[k] != v for k, v in actual.items()):
            raise ValueError(f"Mismatch against official corpus: {actual}")
        if args.output:
            args.output.hardlink_to(path)
        print(json.dumps(actual))


if __name__ == "__main__":
    main()
