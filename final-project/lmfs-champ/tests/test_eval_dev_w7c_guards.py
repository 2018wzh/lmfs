"""Unit tests for opt-in --use-w7c-guards flag in eval/eval_dev.py."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.eval_dev import ERROR_TAGS, PublicQuestion, Solver
from harness.sandbox import SandboxPool
from serving.backend import GenerationResult


class DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1] * max(1, len(text) // 4)


class DummyBackend:
    def __init__(self, responses: dict[str, str]) -> None:
        self.responses = responses
        self.tokenizer = DummyTokenizer()
        self.prompts: list[str] = []

    async def generate(self, req: Any) -> GenerationResult:
        self.prompts.append(req.prompt)
        for key, text in self.responses.items():
            if key in req.prompt:
                return GenerationResult(
                    request_id=req.request_id,
                    text=text,
                    token_ids=(1, 2),
                    finish_reason="stop",
                    ttft_ms=1.0,
                    elapsed_ms=1.0,
                )
        return GenerationResult(
            request_id=req.request_id,
            text="",
            token_ids=(),
            finish_reason="stop",
            ttft_ms=1.0,
            elapsed_ms=1.0,
        )


def test_math_w7c_guard_opt_in_preserves_legacy_default() -> None:
    q = PublicQuestion(
        id="math-test-1",
        kind="math",
        prompt="计算 7 除以 2 的精确值。",
        image=None,
    )
    responses = {
        "[MATH]": "3.5",
        "[CALC]": "result = 7 / 2\nresult = int(result)\nresult",
    }
    with SandboxPool(1) as pool:
        legacy_solver = Solver(DummyBackend(responses), pool, None, max_model_len=8192)
        assert legacy_solver.use_w7c_guards is False
        legacy_sub = asyncio.run(legacy_solver.solve(q))
        assert legacy_sub.fast == "3.5"
        # Legacy default unconditionally overwrites Fast with CALC value ("3")
        assert legacy_sub.final == "3"

        guarded_solver = Solver(DummyBackend(responses), pool, None, max_model_len=8192, use_w7c_guards=True)
        assert guarded_solver.use_w7c_guards is True
        guarded_sub = asyncio.run(guarded_solver.solve(q))
        assert guarded_sub.fast == "3.5"
        # W7-C guard rejects blind int() truncation and preserves valid Fast ("3.5")
        assert guarded_sub.final == "3.5"
        assert guarded_sub.diagnostics["math_verify_decision"] == "reject_precision_loss"


def test_code_w7c_guard_triggers_repair_on_broken_body() -> None:
    q = PublicQuestion(
        id="code-test-1",
        kind="code",
        prompt="返回整数的两倍。\ndef double(x):",
        image=None,
    )
    # Indented body line has a syntax error; legacy extract_code_submission strips trailing invalid lines?
    # With W7-C guards, raw_ast_valid=False is explicitly recorded and triggers repair.
    responses = {
        "修复并只输出完整 Python 源码": "def double(x):\n    return x * 2\n",
        "[CODE]": "def double(x):\n    y = x * 2\n    if (y > 0:\n        return y\n    return y\n",
    }
    with SandboxPool(1) as pool:
        guarded_solver = Solver(DummyBackend(responses), pool, None, max_model_len=8192, use_w7c_guards=True)
        sub = asyncio.run(guarded_solver.solve(q))
        assert sub.diagnostics["raw_ast_valid"] is False
        assert ERROR_TAGS.PROGRAM_SYNTAX.value in sub.error_tags
        assert sub.final == "def double(x):\n    return x * 2"
        assert sub.diagnostics["repair_raw_ast_valid"] is True
        assert sub.diagnostics["repair_ast_error"] is None


def test_math_w7c_guard_works_without_harness_solvers(monkeypatch: Any) -> None:
    """Reproduces target5090 missing harness.solvers ModuleNotFoundError across agree/conflict/rescue."""
    monkeypatch.setitem(sys.modules, "harness.solvers", None)
    cases = [
        (
            "math-agree",
            "直角边 6 和 8，斜边是多少？",
            "10",
            "import math\nx=math.hypot(6, 8)\nresult = x\nprint(result)",
            "10",
            "agree_boost",
        ),
        (
            "math-conflict",
            "180 - 52 - 68 = ?",
            "60",
            "result = 180 - 52 - 69\nprint(result)",
            "59",
            "accept_verified_calc",
        ),
        (
            "math-redundant-deg-0810",
            "求该三角形的顶角是多少度？",
            "52.5",
            "import math\nresult = math.degrees(52.5)\nprint(result)",
            "52.5",
            "reject_redundant_degrees",
        ),
        (
            "math-rescue",
            "180 - 52 - 68 = ?",
            "六十",
            "result = 180 - 52 - 68\nprint(result)",
            "60",
            "accept_calc_no_fast",
        ),
    ]
    with SandboxPool(1) as pool:
        for qid, prompt, fast_text, calc_text, expected_final, expected_decision in cases:
            q = PublicQuestion(id=qid, kind="math", prompt=prompt, image=None)
            solver = Solver(
                DummyBackend({"[MATH]": fast_text, "[CALC]": calc_text}),
                pool,
                None,
                max_model_len=8192,
                use_w7c_guards=True,
            )
            sub = asyncio.run(solver.solve(q))
            assert ERROR_TAGS.BACKEND_ERROR.value not in sub.error_tags
            assert "solver_error" not in sub.diagnostics
            assert sub.final == expected_final
            assert sub.diagnostics["math_verify_decision"] == expected_decision
