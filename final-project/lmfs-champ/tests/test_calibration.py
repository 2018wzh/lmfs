"""Unit tests for single-parameter Cast temperature scaling and buzz gating."""
from __future__ import annotations

import asyncio
import math
import random

import pytest

from contracts import prompt_protocol as pp
from harness.calibration import apply_temperature, fit_temperature, should_buzz_cast
from harness.session import QuestionSession
from harness.solvers import CastSolver, build_solver_registry
from serving.backend import ChoiceScores


def _sample_categorical(probs: list[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += p
        if u <= acc:
            return idx
    return len(probs) - 1


def test_fit_temperature_recovers_overconfident_synthetic_logits() -> None:
    rng = random.Random(42)
    t_true = 2.5
    n_classes = 9
    n_samples = 1500
    logits_list: list[list[float]] = []
    targets: list[int] = []
    for _ in range(n_samples):
        base = [rng.gauss(0.0, 1.5) for _ in range(n_classes)]
        true_probs = apply_temperature(base, 1.0)
        y = _sample_categorical(true_probs, rng)
        # Emit overconfident logits scaled by t_true so optimal calibration is T* ~= 2.5.
        logits_list.append([z * t_true for z in base])
        targets.append(y)

    result = fit_temperature(logits_list, targets)
    assert result["n_samples"] == n_samples
    assert abs(result["temperature"] - t_true) < 0.25
    assert result["nll_after"] < result["nll_before"]
    assert result["ece_after"] < result["ece_before"]
    assert result["mean_top1_prob_after"] < result["mean_top1_prob_before"]
    assert result["hiconf_08_err_after"] <= result["hiconf_08_err_before"]

    # Confirm 100% argmax preservation.
    for logits in logits_list[:100]:
        p_raw = apply_temperature(logits, 1.0)
        p_cal = apply_temperature(logits, result["temperature"])
        assert max(range(n_classes), key=lambda i: p_raw[i]) == max(range(n_classes), key=lambda i: p_cal[i])


def test_cast_solver_temperature_scaling_and_default_noop() -> None:
    names = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬"]
    prompt = "候选名单：\n" + "\n".join(f"{chr(65 + i)} {name}" for i, name in enumerate(names))
    token_ids = tuple(pp.QWEN35_TOKEN_IDS["cast"])
    raw_logits = [3.0, 0.5, -1.0, -2.0, -2.5, -3.0, -3.0, -3.0, -3.0]
    raw_probs = tuple(apply_temperature(raw_logits, 1.0))
    m = max(raw_logits)
    lse = m + math.log(sum(math.exp(x - m) for x in raw_logits))
    logprobs = tuple(x - lse for x in raw_logits)
    fake_scores = ChoiceScores(
        token_ids=token_ids,
        logprobs=logprobs,
        probs=raw_probs,
        top1=token_ids[0],
        top2=token_ids[1],
        margin=raw_probs[0] - raw_probs[1],
        entropy=0.2,
        elapsed_ms=10.0,
    )

    class _FakeBackend:
        async def score(self, *args, **kwargs):
            return fake_scores

    async def _run(temp: float):
        solver = CastSolver(cast_temperature=temp)
        session = QuestionSession(
            question_id="q1",
            kind="cast",
            backend=_FakeBackend(),
            solver=solver,
            state={"kind": "cast", "prompt": prompt},
            deadline_s=10.0,
        )
        return await solver.fast(session)

    cand_default = asyncio.run(_run(1.0))
    cand_scaled = asyncio.run(_run(2.0))
    assert cand_default is not None and cand_scaled is not None
    assert cand_default.answer == cand_scaled.answer == "甲"
    assert cand_default.confidence == pytest.approx(raw_probs[0])
    assert cand_scaled.confidence < cand_default.confidence
    assert cand_scaled.confidence == pytest.approx(apply_temperature(logprobs, 2.0)[0])

    # Verify build_solver_registry wires cast_temperature cleanly.
    reg = build_solver_registry(cast_temperature=1.8)
    assert isinstance(reg["cast"], CastSolver)
    assert reg["cast"].cast_temperature == pytest.approx(1.8)


def test_should_buzz_cast_and_validation() -> None:
    # At q_opp=0.35, breakeven is 40*p*0.35 - 5*p - 1.75 = 9*p - 1.75 > 0 => p > 0.1944...
    assert should_buzz_cast(0.20, q_opp=0.35) is True
    assert should_buzz_cast(0.19, q_opp=0.35) is False
    assert should_buzz_cast(0.0, q_opp=0.35) is False

    with pytest.raises(ValueError):
        apply_temperature([], 1.0)
    with pytest.raises(ValueError):
        apply_temperature([1.0, 2.0], 0.0)
    with pytest.raises(ValueError):
        fit_temperature([], [])
