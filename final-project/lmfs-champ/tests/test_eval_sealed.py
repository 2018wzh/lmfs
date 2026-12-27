"""Unit tests for eval/eval_sealed.py guards, Cast calibration extraction, and rehearsal flag forwarding."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARENA_ROOT = ROOT.parent / "final-project-arena"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ARENA_ROOT) not in sys.path:
    sys.path.insert(0, str(ARENA_ROOT))

from contracts import prompt_protocol as pp
from eval import eval_dev, eval_sealed, rehearse_live_pk


def test_eval_dev_require_dev_rejects_sealed_splits() -> None:
    eval_dev.require_dev("dev")
    with pytest.raises(ValueError):
        eval_dev.require_dev("calib")
    with pytest.raises(ValueError):
        eval_dev.require_dev("locked_holdout")


def test_eval_sealed_requires_one_shot_and_refuses_overwrite(tmp_path: Path) -> None:
    out_new = tmp_path / "fresh_out"
    with pytest.raises(ValueError, match="confirm-one-shot"):
        eval_sealed.ensure_one_shot("calib", False, out_new)
    with pytest.raises(ValueError, match="confirm-one-shot"):
        eval_sealed.ensure_one_shot("locked_holdout", False, out_new)

    out_existing = tmp_path / "existing_out"
    out_existing.mkdir()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        eval_sealed.ensure_one_shot("calib", True, out_existing)

    # Rejects dev or unknown split
    with pytest.raises(ValueError):
        eval_sealed.ensure_one_shot("dev", True, out_new)

    # Passes for valid sealed split + confirm + fresh dir
    eval_sealed.ensure_one_shot("calib", True, out_new)
    eval_sealed.ensure_one_shot("locked_holdout", True, out_new)


def test_cast_calibration_extraction_fit_brier_and_argmax_preservation() -> None:
    names = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬"]
    prompt = "候选名单：\n" + "\n".join(f"{chr(65 + i)} {name}" for i, name in enumerate(names))
    token_ids = list(pp.QWEN35_TOKEN_IDS["cast"])

    details = []
    refs = {}
    for i in range(6):
        target_idx = i % 9
        # Overconfident synthetic logprobs (scaled up).
        logits = [(-4.0 if k != target_idx else 4.0) if (i % 3 != 0) else (2.5 if k == (target_idx + 1) % 9 else (1.5 if k == target_idx else -3.0)) for k in range(9)]
        m = max(logits)
        lse = m + math.log(sum(math.exp(x - m) for x in logits))
        logprobs = [x - lse for x in logits]
        qid = f"bank-02-{i + 1:02d}"
        refs[qid] = {
            "kind": "cast",
            "prompt": prompt,
            "reference": f"{names[target_idx]}（测试）\n其他可接受写法：{names[target_idx]}",
        }
        details.append({
            "id": qid,
            "kind": "cast",
            "diagnostics": {
                "visible_tiles": [1, 5],
                "masked_image_sha256": f"sha_{i}",
                "choice_scores": {
                    "token_ids": token_ids,
                    "logprobs": logprobs,
                },
                # Full-image control must NOT be mixed into calibration records.
                "cast_full_image_control": {
                    "answer": names[(target_idx + 2) % 9],
                    "choice_scores": {
                        "token_ids": token_ids,
                        "logprobs": [0.0] * 9,
                    },
                },
            },
        })

    # Include a non-cast row to verify filtering.
    details.append({"id": "bank-02-99", "kind": "math", "diagnostics": {}})

    records = eval_sealed.extract_cast_calibration_records(details, refs)
    assert len(records) == 6
    for idx, rec in enumerate(records):
        assert set(rec.keys()) == {
            "id",
            "candidate_names",
            "token_ids",
            "logprobs",
            "target_index",
            "visible_tiles",
            "image_sha256",
        }
        assert 0 <= rec["target_index"] <= 8
        assert rec["target_index"] == idx % 9
        assert rec["visible_tiles"] == [1, 5]
        assert rec["image_sha256"] == f"sha_{idx}"
        assert len(rec["logprobs"]) == 9
        assert len(rec["token_ids"]) == 9

    res = eval_sealed.fit_and_summarize_cast_temperature(records, input_sha256="abc123", split="calib")
    assert res["split"] == "calib"
    assert res["n_samples"] == 6
    assert 0.25 <= res["temperature"] <= 10.0
    assert res["top1_match_rate"] == 1.0
    assert res["nll_after"] <= res["nll_before"]
    assert 0.0 <= res["brier_before"] <= 2.0
    assert 0.0 <= res["brier_after"] <= 2.0
    assert res["input_sha256"] == "abc123"

    # Evaluate calibrated temperature helper
    ev = eval_sealed.evaluate_cast_temperature(records, res["temperature"])
    assert ev["top1_match_rate"] == 1.0
    assert ev["brier_calibrated"] == pytest.approx(res["brier_after"])
    assert ev["nll_calibrated"] == pytest.approx(res["nll_after"])
    assert ev["ece_calibrated"] == pytest.approx(res["ece_after"])


def test_brier_score_exact_values() -> None:
    assert eval_sealed.brier_score([[1.0, 0.0, 0.0]], [0]) == pytest.approx(0.0)
    assert eval_sealed.brier_score([[0.0, 1.0, 0.0]], [0]) == pytest.approx(2.0)
    assert eval_sealed.brier_score([[0.5, 0.5]], [0]) == pytest.approx(0.5)


def test_rehearse_spawn_pk_server_forwards_flags(tmp_path: Path) -> None:
    log_path = tmp_path / "srv.log"
    with patch("eval.rehearse_live_pk.subprocess.Popen") as mock_popen:
        rehearse_live_pk._spawn_pk_server(
            port=18101,
            backend_url="http://127.0.0.1:18084/v1/",
            model_path="/fake/model",
            help_if_free=True,
            log_path=log_path,
            cast_temperature=1.75,
            arc_search_budget_s=3.5,
        )
        assert mock_popen.called
        cmd = mock_popen.call_args.args[0]
        assert "--cast-temperature" in cmd
        assert cmd[cmd.index("--cast-temperature") + 1] == "1.75"
        assert "--arc-search-budget-s" in cmd
        assert cmd[cmd.index("--arc-search-budget-s") + 1] == "3.5"
        assert "--help-if-free" in cmd
