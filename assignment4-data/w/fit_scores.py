"""Recover the domain classifier and Qwen preference head from frozen samples."""

import argparse
from pathlib import Path

import numpy as np


def fit_preference(pairs):
    from scipy.optimize import minimize
    from scipy.special import expit

    differences, labels = [], []
    for path in sorted(pairs.glob("*.npz")):
        with np.load(path) as data:
            differences.append(data["x"])
            labels.append(data["y"])
    x = np.vstack(differences).astype("d")
    y = np.concatenate(labels)
    cut = int(len(y) * 0.88)

    def objective(w):
        z = x[:cut] @ w
        loss = np.logaddexp(0, z).sum() - y[:cut] @ z + 0.1 * (w @ w)
        return loss, x[:cut].T @ (expit(z) - y[:cut]) + 0.2 * w

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    mask = y[cut:] != 0.5
    accuracy = np.mean(((x[cut:] @ result.x)[mask] > 0) == (y[cut:][mask] > 0.5))
    print("pairs", len(y), "held-out decisive pairs", mask.sum(), "accuracy", accuracy)
    return result.x.astype("f")


def sample(path, limit, rng):
    x = np.fromfile(path, dtype="<u2")
    ends = np.flatnonzero(x == 50256)
    starts = np.r_[0, ends[:-1] + 1]
    ids = rng.permutation(np.flatnonzero(ends - starts >= 128))[:limit]
    return [x[starts[i] : min(ends[i], starts[i] + 1024)].astype("i4") for i in ids]


def fit_domain(positive, negative):
    rng = np.random.default_rng(91023)
    pos = sample(positive, 15000, rng)
    neg = sample(negative, len(pos), rng)
    if not pos or len(pos) != len(neg):
        raise ValueError("Expected balanced samples")
    docs = pos + neg
    lengths = np.array([len(x) * 2 - 1 for x in docs])
    starts = np.r_[0, lengths.cumsum()[:-1]]
    features = np.concatenate(
        [np.r_[x, 50257 + (x[:-1].astype("i8") * 50257 + x[1:]) % 262139].astype("i4") for x in docs]
    )
    normalizer = 1 / np.sqrt(lengths)
    labels = (np.arange(len(docs)) < len(pos)).astype(float)
    weights = np.zeros(50257 + 262139)
    accum = np.ones_like(weights)
    for _ in range(32):
        logits = np.add.reduceat(weights[features], starts) * normalizer
        error = labels - 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
        gradient = (
            np.bincount(features, np.repeat(error * normalizer, lengths), minlength=len(weights)) - 0.25 * weights
        )
        accum += gradient**2
        weights += 0.65 * gradient / np.sqrt(accum)
    print("documents per class", len(pos))
    return weights.astype("f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="model", required=True)
    teacher = subs.add_parser("teacher")
    teacher.add_argument("pairs", type=Path)
    classifier = subs.add_parser("domain")
    classifier.add_argument("paloma", type=Path)
    classifier.add_argument("negative", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    weights = fit_preference(args.pairs) if args.model == "teacher" else fit_domain(args.paloma, args.negative)
    with args.output.open("xb") as f:
        np.save(f, weights)
