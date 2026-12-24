"""Check a w run against the published corpus, training files, weights and scores."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def check_digest(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-bin", type=Path)
    parser.add_argument("--outputs", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    result = json.loads((root / "result.json").read_text())
    for name, expected in result["source_sha256"].items():
        check_digest(root.parent / name, expected)
    if args.train_bin:
        check_digest(args.train_bin, result["corpus"]["sha256"])
    if args.outputs:
        check_digest(args.outputs / "model.pt", result["model_sha256"])
        saved = json.loads((args.outputs / "validation_results.json").read_text())
        if (
            saved["step"] != 50000
            or saved["validation_losses"] != result["losses"]
            or saved["last_8_mean"] != result["mean"]
        ):
            raise ValueError("Validation record differs from w")
    if len(result["losses"]) != 25 or statistics.mean(result["losses"][-8:]) != result["mean"]:
        raise ValueError("Invalid w score")
    print("w", result["mean"], result["run"])


if __name__ == "__main__":
    main()
