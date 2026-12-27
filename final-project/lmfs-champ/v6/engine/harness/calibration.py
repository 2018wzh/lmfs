"""Single-parameter temperature scaling and buzz gating for Cast (R6 Section 5)."""
from __future__ import annotations

import math
from typing import Any, Sequence


def apply_temperature(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Return calibrated softmax(logits / temperature) probabilities."""
    if not logits:
        raise ValueError("logits must be non-empty")
    t = float(temperature)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    scaled = [float(x) / t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    z = sum(exps)
    return [e / z for e in exps]


def _nll(logits_list: Sequence[Sequence[float]], targets: Sequence[int], temperature: float) -> float:
    total = 0.0
    for logits, y in zip(logits_list, targets):
        probs = apply_temperature(logits, temperature)
        p = max(probs[y], 1e-15)
        total -= math.log(p)
    return total / len(targets)


def _metrics(probs_list: Sequence[Sequence[float]], targets: Sequence[int], n_bins: int = 10) -> dict[str, Any]:
    n = len(targets)
    correct = 0
    top1_probs: list[float] = []
    hits: list[int] = []
    hi_total = 0
    hi_err = 0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]

    for probs, y in zip(probs_list, targets):
        pred = max(range(len(probs)), key=lambda i: probs[i])
        conf = probs[pred]
        hit = int(pred == y)
        correct += hit
        top1_probs.append(conf)
        hits.append(hit)
        if conf >= 0.8:
            hi_total += 1
            hi_err += 1 - hit
        b = min(n_bins - 1, int(conf * n_bins))
        bins[b].append((conf, hit))

    ece = 0.0
    for bucket in bins:
        if bucket:
            avg_conf = sum(c for c, _ in bucket) / len(bucket)
            avg_acc = sum(h for _, h in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_acc - avg_conf)

    return {
        "accuracy": correct / n,
        "ece": ece,
        "mean_top1_prob": sum(top1_probs) / n,
        "hiconf_08_err": (hi_err / hi_total) if hi_total else 0.0,
    }


def fit_temperature(
    logits_list: list[list[float]],
    targets: list[int],
    t_min: float = 0.25,
    t_max: float = 10.0,
) -> dict[str, Any]:
    """Fit a single scalar temperature T* > 0 minimizing negative log-likelihood."""
    if not logits_list or len(logits_list) != len(targets):
        raise ValueError("logits_list and targets must be non-empty and of equal length")
    if not (0.0 < t_min < t_max):
        raise ValueError(f"Expected 0 < t_min < t_max, got ({t_min}, {t_max})")
    for logits, y in zip(logits_list, targets):
        if not (0 <= y < len(logits)):
            raise ValueError(f"Target index {y} out of range for {len(logits)} classes")

    # Coarse log-spaced grid + golden-section refinement on log(T).
    n_grid = 64
    log_min, log_max = math.log(t_min), math.log(t_max)
    step = (log_max - log_min) / n_grid
    best_i = min(range(n_grid + 1), key=lambda i: _nll(logits_list, targets, math.exp(log_min + i * step)))
    a = log_min + max(0, best_i - 1) * step
    b = log_min + min(n_grid, best_i + 1) * step
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = _nll(logits_list, targets, math.exp(c)), _nll(logits_list, targets, math.exp(d))
    for _ in range(50):
        if abs(b - a) < 1e-6:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _nll(logits_list, targets, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _nll(logits_list, targets, math.exp(d))
    t_star = math.exp(0.5 * (a + b))

    probs_before = [apply_temperature(z, 1.0) for z in logits_list]
    probs_after = [apply_temperature(z, t_star) for z in logits_list]
    m_before = _metrics(probs_before, targets)
    m_after = _metrics(probs_after, targets)
    assert m_before["accuracy"] == m_after["accuracy"], "Temperature scaling must preserve argmax accuracy"

    return {
        "temperature": t_star,
        "n_samples": len(targets),
        "nll_before": _nll(logits_list, targets, 1.0),
        "nll_after": _nll(logits_list, targets, t_star),
        "ece_before": m_before["ece"],
        "ece_after": m_after["ece"],
        "accuracy": m_after["accuracy"],
        "mean_top1_prob_before": m_before["mean_top1_prob"],
        "mean_top1_prob_after": m_after["mean_top1_prob"],
        "hiconf_08_err_before": m_before["hiconf_08_err"],
        "hiconf_08_err_after": m_after["hiconf_08_err"],
    }


def should_buzz_cast(p_cal: float, q_opp: float = 0.35) -> bool:
    """R6 relative buzz payoff gate: Delta = 40*p*q - 5*p - 5*q > 0."""
    return (40.0 * p_cal * q_opp - 5.0 * p_cal - 5.0 * q_opp) > 0.0
