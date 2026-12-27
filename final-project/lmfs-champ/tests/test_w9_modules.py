"""Unit tests for W9-B modules: object_policy, cast_ensemble, code_codet, math_fusion, arc_cpu_solver."""
from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import arc_cpu_solver, cast_ensemble, code_codet, math_fusion, object_policy


# ---------------------------------------------------------------------------
# 1. harness/object_policy.py
# ---------------------------------------------------------------------------


def test_pair_pk_object_events_dual_and_legacy():
    state = {
        "number": 3,
        "turn": 4,
        "active": "A",
        "events": [
            {"number": 3, "turn": 1, "team": "A", "action": "ask", "value": "它是生物吗？", "rev": 1},
            {"number": 3, "turn": 1, "team": "A", "action": "yes", "rev": 2},
            {"number": 3, "turn": 2, "team": "B", "action": "answer", "value": "猫", "rev": 3},
            {"number": 3, "turn": 2, "team": "B", "action": "wrong", "rev": 4},
            {"number": 3, "turn": 3, "team": "A", "action": "timeout", "rev": 5},
            {"number": 3, "turn": 4, "team": "B", "action": "ask", "value": "它会飞吗？", "reply": "no", "rev": 6},
        ],
    }
    turns = object_policy.pair_pk_object_events(state)
    assert len(turns) == 4
    assert turns[0] == {"turn": 1, "team": "A", "action": "ask", "text": "它是生物吗？", "verdict": "yes", "rev": 2}
    assert turns[1] == {"turn": 2, "team": "B", "action": "answer", "text": "猫", "verdict": "wrong", "rev": 4}
    assert turns[2]["action"] == "timeout" and turns[2]["verdict"] == "timeout"
    assert turns[3]["action"] == "ask" and turns[3]["verdict"] == "no"

    v1 = object_policy.object_state_version(state)
    state_copy = dict(state)
    state_copy["events"] = list(state["events"]) + [
        {"number": 3, "turn": 5, "team": "A", "action": "ask", "value": "它很大吗？", "rev": 7},
        {"number": 3, "turn": 5, "team": "A", "action": "yes", "rev": 8},
    ]
    v2 = object_policy.object_state_version(state_copy)
    assert v1 != v2
    assert isinstance(v1, tuple)


def test_parse_bitvector_and_compute_ig_and_risk():
    assert object_policy.parse_bitvector("11001010", 8) == list("11001010")
    assert object_policy.parse_bitvector("1 1 0 ? 1 0 1 0", 8) == list("110?1010")
    assert object_policy.parse_bitvector("110", 8) is None
    assert object_policy.parse_bitvector("invalid", 4) is None

    # Perfect 50/50 split with p_other=0.25 -> IG = 1.0 - 0.25 = 0.75 bits
    m_split = object_policy.compute_ig_and_risk(["1", "1", "0", "0"], [1, 1, 1, 1], p_other=0.25)
    assert math.isclose(m_split["ig"], 0.75, abs_tol=1e-6)
    assert math.isclose(m_split["uncertain_frac"], 0.0, abs_tol=1e-6)
    assert math.isclose(m_split["r_opp"], 0.375, abs_tol=1e-6)

    # All uncertain '?' -> IG = 0.0, uncertain_frac = 1.0
    m_unc = object_policy.compute_ig_and_risk(["?", "?", "?", "?"], [1, 1, 1, 1], p_other=0.25)
    assert math.isclose(m_unc["ig"], 0.0, abs_tol=1e-6)
    assert math.isclose(m_unc["uncertain_frac"], 1.0, abs_tol=1e-6)
    assert math.isclose(m_unc["r_opp"], 0.0, abs_tol=1e-6)

    # Skewed split with one dominant yes candidate has high r_opp
    m_skew = object_policy.compute_ig_and_risk(["1", "0", "0", "0"], [10, 1, 1, 1], p_other=0.25)
    assert m_skew["r_opp"] > m_split["r_opp"]


def test_object_policy_modes_and_no_repeat():
    async def check():
        pub = {
            "prompt": "开局提示：目标属于「动植物」。\n20 问猜物。",
            "active": "A",
            "turn": 3,
            "remaining": 18,
            "events": [
                {"turn": 1, "team": "A", "action": "ask", "value": "它是动物吗？", "reply": "yes"},
                {"turn": 2, "team": "B", "action": "answer", "value": "大象", "reply": "wrong"},
            ],
        }

        async def mock_gen(prompt: str, max_tokens: int, temp: float = 0.0):
            if "列出" in prompt and "顿号分隔" in prompt:
                return "大象、猫、狗、兔子、狐狸、考拉、袋鼠、熊猫"
            if "1=是" in prompt:
                if "水里" in prompt:
                    return "0000000"
                if "袋子" in prompt:
                    return "0000110"
                return "1110000"
            if "工作原理" in prompt:
                return "它有育儿袋吗？"
            if "常见用途" in prompt:
                return "它是动物吗？"  # repeat should be filtered
            if "物理结构" in prompt:
                return "它生活在澳大利亚吗？"
            if "出现环境" in prompt:
                return "它主要在水里生活吗？"
            return "它有尾巴吗？"

        pol_ef = object_policy.ObjectPolicy(mode="entropy_first")
        d_ef = await pol_ef.decide(pub, mock_gen)
        assert d_ef.action == "ask" and d_ef.text.endswith("？")

        pol_cf = object_policy.ObjectPolicy(mode="candidate_first")
        d_cf = await pol_cf.decide(pub, mock_gen)
        assert d_cf.action == "ask"
        assert "大象" not in d_cf.candidates  # wrong guess excluded
        assert len(d_cf.candidates) == 7

        pol_sig = object_policy.ObjectPolicy(mode="self_ig")
        d_sig = await pol_sig.decide(pub, mock_gen)
        assert d_sig.action == "ask"
        assert d_sig.text != "它是动物吗？"
        assert d_sig.top_question_score is not None

        pol_csig = object_policy.ObjectPolicy(mode="competitive_self_ig")
        d_csig = await pol_csig.decide(pub, mock_gen)
        assert d_csig.action == "ask"
        assert d_csig.diagnostics["question_scores"]

        # Safe handling when generate_fn returns None everywhere
        async def none_gen(prompt: str, max_tokens: int, temp: float = 0.0):
            return None

        d_none = await pol_csig.decide(pub, none_gen)
        assert d_none.action == "ask" and len(d_none.text) > 0

        # Competitive switch to guess when turn >= 6 and last opponent ask was yes with <=5 candidates
        pub_late = {
            "prompt": "开局提示：目标属于「动植物」。",
            "active": "A",
            "turn": 8,
            "remaining": 13,
            "events": [
                {"turn": 7, "team": "B", "action": "ask", "value": "它吃桉树叶吗？", "reply": "yes"},
            ],
        }

        async def small_cand_gen(prompt: str, max_tokens: int, temp: float = 0.0):
            return "考拉、树袋熊、袋鼠"

        d_switch = await pol_csig.decide(pub_late, small_cand_gen)
        assert d_switch.action == "answer" and d_switch.text == "考拉"

    asyncio.run(check())


# ---------------------------------------------------------------------------
# 2. harness/cast_ensemble.py
# ---------------------------------------------------------------------------


def test_cast_ensemble_cyclic_shift_and_jsd():
    names = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬"]
    assert cast_ensemble.cyclic_shift_candidates(names, 0) == names
    assert cast_ensemble.cyclic_shift_candidates(names, 3)[:3] == ["丁", "戊", "己"]
    assert cast_ensemble.compute_jsd([[1.0, 0.0], [1.0, 0.0]]) == 0.0
    assert math.isclose(cast_ensemble.compute_jsd([[1.0, 0.0], [0.0, 1.0]]), 1.0, abs_tol=1e-6)

    raw_prompt = "请识别图中角色。\n候选名单：" + "、".join(names)

    async def check():
        async def mock_score(prompt: str, token_ids: tuple[int, ...], image):
            assert len(token_ids) == 9
            # Identify where target "丙" sits in this shifted menu and boost it.
            target_idx = 0
            for line in prompt.splitlines():
                if len(line) >= 3 and line[0] in "ABCDEFGHI" and line[2:].startswith("丙"):
                    target_idx = "ABCDEFGHI".index(line[0])
                    break
            lp = [-2.0] * 9
            lp[target_idx] = 4.0
            lp[(target_idx + 1) % 9] = 1.5
            return SimpleNamespace(logprobs=lp)

        res = await cast_ensemble.score_cast_ensemble(mock_score, raw_prompt, None)
        assert res is not None
        assert res.best_name == "丙"
        assert res.agreement_3way == 3
        assert res.top2_stable is True
        assert res.jsd < 1e-6
        assert math.isclose(sum(res.probs.values()), 1.0, abs_tol=1e-6)

        # Excluded candidate cannot be chosen as best_name.
        res_excl = await cast_ensemble.score_cast_ensemble(mock_score, raw_prompt, None, excluded=["丙"])
        assert res_excl is not None and res_excl.best_name != "丙"

        # [PICK] masks revealed tiles.
        async def mock_pick(prompt: str, token_ids: tuple[int, ...], image):
            assert len(token_ids) == 9
            # Give tile 5 highest score, tile 3 second highest.
            lp = [0.0] * 9
            lp[4] = 10.0  # tile 5
            lp[2] = 5.0   # tile 3
            return SimpleNamespace(logprobs=lp)

        tile, meta = await cast_ensemble.choose_tile_with_pick(mock_pick, raw_prompt, None, revealed_tiles=[5])
        assert tile == 3
        assert meta["source"] == "pick_head"
        assert 5 not in meta["scores"]

        # Fallback on None score.
        async def none_pick(prompt: str, token_ids: tuple[int, ...], image):
            return None

        tile_fb, meta_fb = await cast_ensemble.choose_tile_with_pick(none_pick, raw_prompt, None, revealed_tiles=[5])
        assert tile_fb == 2
        assert meta_fb["source"] == "fallback_none"

    asyncio.run(check())


# ---------------------------------------------------------------------------
# 3. harness/code_codet.py
# ---------------------------------------------------------------------------


def test_code_codet_filter_cluster_and_c0_guard():
    assert code_codet.extract_func_signature("Write foo\n\ndef foo(a, b=1):\n") == ("foo", 2)

    kept, dropped = code_codet.filter_generated_asserts(
        [
            "assert foo(1, 2) == 3",
            "assert foo(1, 2) == 3",          # dup input
            "assert foo(1, 2) == foo(1, 2)",  # tautology
            "assert 1 == 1",                  # literal tautology
            "assert foo(1.0, 2) == 3.0",      # float eq
            "assert bar(1, 2) == 3",          # wrong func
            "assert foo(1) == 1",             # arity mismatch
            "assert foo(open('x'), 1) == 1",  # disallowed call
            "not an assert",
        ],
        "foo",
        expected_arity=2,
    )
    assert len(kept) == 1 and kept[0].line == "assert foo(1, 2) == 3"
    assert len(dropped) == 8

    tests = [
        code_codet.TestCaseSpec("assert foo(1, 2) == 3", "gold", 10.0, "public"),
        code_codet.TestCaseSpec("assert foo(2, 3) == 5", "bronze", 1.0, "T0"),
        code_codet.TestCaseSpec("assert foo(0, 0) == 0", "bronze", 1.0, "T1"),
    ]
    cands = [
        {"source": "C0", "code": "def foo(a,b): return a+b", "valid": True, "is_c0": True, "count": 1},
        {"source": "C1", "code": "def foo(a,b): return a+b+0", "valid": True, "is_c0": False, "count": 1},
    ]

    # Single Bronze assert alone MUST NOT replace C0!
    mat_one_bronze = [
        {"results": [{"passed": True}, {"passed": False}, {"passed": True}], "crash": False},
        {"results": [{"passed": True}, {"passed": True}, {"passed": True}], "crash": False},
    ]
    clusters, _ = code_codet.cluster_and_score_codet(cands, tests, mat_one_bronze)
    c0_cl = next(g for g in clusters if g["contains_c0"])
    best_cl = clusters[0]
    replace, reason = code_codet.should_replace_c0(c0_cl, best_cl, tests)
    assert replace is False and reason == "keep_c0_protected"

    # Two independent discriminating tests with no Gold regression DO replace C0.
    mat_two_bronze = [
        {"results": [{"passed": True}, {"passed": False}, {"passed": False}], "crash": False},
        {"results": [{"passed": True}, {"passed": True}, {"passed": True}], "crash": False},
    ]
    clusters2, _ = code_codet.cluster_and_score_codet(cands, tests, mat_two_bronze)
    c0_cl2 = next(g for g in clusters2 if g["contains_c0"])
    replace2, reason2 = code_codet.should_replace_c0(c0_cl2, clusters2[0], tests)
    assert replace2 is True and reason2 == "discriminating_tests_2"

    # Full async run_codet smoke test with repair.
    async def check_run():
        raw_prompt = "Return a + b.\n\ndef add(a, b):"
        call_n = 0

        async def mock_gen_many(specs):
            nonlocal call_n
            call_n += 1
            if call_n == 1:
                return [
                    "def add(a, b):\n    return a - b",  # C0 buggy
                    "def add(a, b):\n    return a + b",  # C1 correct
                    "def add(a, b):\n    return a + b",  # C2 dup AST
                    "def add(a, b):\n    return b + a",  # C3 distinct AST, same behavior
                    "assert add(1, 2) == 3\nassert add(5, 5) == 10",
                    "assert add(0, 0) == 0",
                ]
            return ["def add(a, b):\n    return a + b"]

        async def mock_verify(codes, test_lines, timeout_s=1.0, total_timeout_s=2.5):
            rows = []
            for code in codes:
                ns = {}
                exec(code, ns)
                res_list = []
                for tl in test_lines:
                    try:
                        exec(tl, ns)
                        res_list.append({"passed": True})
                    except Exception as exc:
                        res_list.append({"passed": False, "error": type(exc).__name__})
                rows.append({"results": res_list, "crash": False})
            return rows

        result = await code_codet.run_codet(raw_prompt, ["assert add(1, 2) == 3"], mock_gen_many, mock_verify, high_temp_k6=False)
        assert result.replaced_c0 is True
        assert result.pass_at_k_proxy is True
        assert "a + b" in result.code or "b + a" in result.code

    asyncio.run(check_run())


def test_code_codet_high_temp_k6_paths_and_guard():
    async def check_k6():
        raw_prompt = "Return a + b.\n\ndef add(a, b):"
        captured_specs = []

        async def mock_gen_many(specs):
            captured_specs.extend(specs)
            return [
                "def add(a, b):\n    return a + b",         # C0
                "def add(a, b):\n    return b + a",         # C1
                "def add(a, b):\n    return int(a + b)",    # C2
                "def add(a, b):\n    return sum((a, b))",   # C3
                "def add(a, b):\n    return a - (-b)",      # C4
                "def add(a, b):\n    return (a + b) * 1",   # C5
                "assert add(1, 2) == 3",                    # T0
                "assert add(0, 0) == 0",                    # T1
                "assert add(-1, 1) == 0",                   # T2
            ]

        async def mock_verify(codes, test_lines, timeout_s=1.0, total_timeout_s=2.5):
            # Force C0 to fail ONLY a single Bronze assert (index 1); C1..C5 pass all.
            rows = []
            for idx in range(len(codes)):
                if idx == 0:
                    rows.append({"results": [{"passed": True}, {"passed": False}, {"passed": True}, {"passed": True}], "crash": False})
                else:
                    rows.append({"results": [{"passed": True}, {"passed": True}, {"passed": True}, {"passed": True}], "crash": False})
            return rows

        result = await code_codet.run_codet(
            raw_prompt,
            ["assert add(1, 2) == 3"],
            mock_gen_many,
            mock_verify,
            enable_repair=False,
            high_temp_k6=True,
        )
        assert len(captured_specs) == 9
        code_specs = captured_specs[:6]
        test_specs = captured_specs[6:9]
        assert [s["tag"] for s in code_specs] == ["C0", "C1", "C2", "C3", "C4", "C5"]
        assert [s["temperature"] for s in code_specs] == [0.0, 0.35, 0.65, 0.85, 0.95, 0.75]
        assert [s["tag"] for s in test_specs] == ["T0", "T1", "T2"]
        assert [s["temperature"] for s in test_specs] == [0.10, 0.25, 0.40]
        # Independent test prompts must see raw_prompt and NEVER generated code bodies.
        for ts in test_specs:
            assert raw_prompt in ts["prompt"]
            assert "sum((a, b))" not in ts["prompt"]
            assert "a - (-b)" not in ts["prompt"]
        assert result.candidates_count == 6
        assert result.tests_used == {"gold": 1, "silver": 0, "bronze": 2}
        # Note: C1..C5 form a consensus cluster of size 5 (>1) with higher score,
        # so now verify single-candidate Bronze protection when only C1 beats C0 on 1 Bronze assert.
        async def mock_gen_two_distinct(specs):
            return [
                "def add(a, b):\n    return a + b",         # C0
                "def add(a, b):\n    return b + a",         # C1
                "def add(a, b):\n    return a + b",         # C2 dup C0
                "def add(a, b):\n    return a + b",         # C3 dup C0
                "def add(a, b):\n    return a + b",         # C4 dup C0
                "def add(a, b):\n    return a + b",         # C5 dup C0
                "assert add(2, 3) == 5",                    # T0
                "assert add(0, 0) == 0",                    # T1
                "assert add(-1, 1) == 0",                   # T2
            ]

        async def mock_verify_single_bronze(codes, test_lines, timeout_s=1.0, total_timeout_s=2.5):
            # codes[0]=C0 (count=5) fails 1 Bronze assert; codes[1]=C1 (count=1) passes all.
            return [
                {"results": [{"passed": True}, {"passed": False}, {"passed": True}, {"passed": True}], "crash": False},
                {"results": [{"passed": True}, {"passed": True}, {"passed": True}, {"passed": True}], "crash": False},
            ]

        protected = await code_codet.run_codet(
            raw_prompt,
            ["assert add(1, 2) == 3"],
            mock_gen_two_distinct,
            mock_verify_single_bronze,
            enable_repair=False,
            high_temp_k6=True,
        )
        assert protected.replaced_c0 is False
        assert protected.replace_reason in ("best_is_c0", "keep_c0_protected")

    asyncio.run(check_k6())


# ---------------------------------------------------------------------------
# 4. harness/math_fusion.py
# ---------------------------------------------------------------------------


def test_math_fusion_parse_multi_calc_and_help():
    assert math_fusion.parse_math_option_value("25%") == (pytest.approx(0.25), "percent")
    assert math_fusion.parse_math_option_value("3/4")[0] == pytest.approx(0.75)
    assert math_fusion.parse_math_option_value("2π")[0] == pytest.approx(2 * math.pi)
    assert math_fusion.parse_math_option_value("3√4cm") == (pytest.approx(6.0), "cm")
    assert math_fusion.parse_math_option_value("无法确定")[0] is None
    assert math_fusion.values_close(float("nan"), 1.0) is False

    async def check():
        from contracts import prompt_protocol as pp

        seen_specs = []

        async def gen_many(specs):
            seen_specs.extend(specs)
            return [
                "print(6 * 7)",
                "a = 6\nb = 7\nprint(a * b)",
                "print(sum([6] * 7))",
                "print(40 + 2)",
            ]

        async def eval_calc(code: str, timeout_s: float):
            if "6 * 7" in code or "a * b" in code or "sum(" in code or "40 + 2" in code:
                return {"value": "42"}
            return {"value": ""}

        res = await math_fusion.run_math_multi_calc("计算6×7", None, "42", True, gen_many, eval_calc)
        assert res["chosen"] == "42"
        assert res["conflict"] is False
        assert res["confidence"] >= 0.92
        assert len(seen_specs) == 4
        expected_prompt = pp.build_math_calc_prompt("计算6×7")
        assert all(s["prompt"] == expected_prompt for s in seen_specs)
        assert all(s["max_tokens"] == 160 for s in seen_specs)
        assert [s["temperature"] for s in seen_specs] == [0.0, 0.20, 0.40, 0.60]

        # Strict Help fusion: single CALC or FAST alone (even with low choice conf) MUST NOT override.
        hint = "A. 10\nB. 20\nC. 42\nD. 50"
        probs_low = {"A": 0.40, "B": 0.25, "C": 0.30, "D": 0.05}
        probs_high = {"A": 0.78, "B": 0.10, "C": 0.08, "D": 0.04}

        single_calc = [{"source": "CALC0", "value": "42", "float_val": 42.0, "ast_sig": "s0", "guard_flag": None}]
        blocked_high = math_fusion.fuse_math_help_evidence(hint, single_calc, probs_high)
        assert blocked_high["fused"] is False and blocked_high["probs"] == probs_high and blocked_high["best"] == "A"
        blocked_low = math_fusion.fuse_math_help_evidence(hint, single_calc, probs_low)
        assert blocked_low["fused"] is False and blocked_low["probs"] == probs_low and blocked_low["best"] == "A"

        fast_plus_one_calc = [
            {"source": "FAST", "value": "42", "float_val": 42.0, "ast_sig": "fast", "guard_flag": None},
            {"source": "CALC0", "value": "42", "float_val": 42.0, "ast_sig": "s0", "guard_flag": None},
        ]
        blocked_fast = math_fusion.fuse_math_help_evidence(hint, fast_plus_one_calc, probs_low)
        assert blocked_fast["fused"] is False and blocked_fast["probs"] == probs_low and blocked_fast["best"] == "A"

        dup_ast_calcs = [
            {"source": "CALC0", "value": "42", "float_val": 42.0, "ast_sig": "same", "guard_flag": None},
            {"source": "CALC1", "value": "42", "float_val": 42.0, "ast_sig": "same", "guard_flag": None},
        ]
        blocked_dup = math_fusion.fuse_math_help_evidence(hint, dup_ast_calcs, probs_low)
        assert blocked_dup["fused"] is False and blocked_dup["probs"] == probs_low and blocked_dup["best"] == "A"

        # Rejected CALC must not count toward consensus.
        rejected_calcs = [
            {"source": "CALC0", "value": "42", "float_val": 42.0, "ast_sig": "s0", "guard_flag": None},
            {"source": "CALC1", "value": "42", "float_val": 42.0, "ast_sig": "s1", "guard_flag": "reject_redundant_degrees"},
        ]
        blocked_rej = math_fusion.fuse_math_help_evidence(hint, rejected_calcs, probs_low)
        assert blocked_rej["fused"] is False and blocked_rej["probs"] == probs_low

        # >= 2 distinct non-rejected CALC scripts matching unique option boosts C.
        strong_ev = [
            {"source": "CALC0", "value": "42", "float_val": 42.0, "ast_sig": "s0", "guard_flag": None},
            {"source": "CALC1", "value": "42", "float_val": 42.0, "ast_sig": "s1", "guard_flag": None},
        ]
        boosted = math_fusion.fuse_math_help_evidence(hint, strong_ev, probs_low)
        assert boosted["fused"] is True and boosted["best"] == "C" and boosted["distinct_calc_count"] == 2

    asyncio.run(check())


# ---------------------------------------------------------------------------
# 5. harness/arc_cpu_solver.py
# ---------------------------------------------------------------------------


def test_arc_cpu_solver_exact_rules_and_abstention():
    # D4 rot90
    g1 = [[1, 2], [3, 4]]
    g2 = [[5, 6, 7], [8, 9, 0]]
    pairs = [(g1, arc_cpu_solver.apply_d4(g1, "rot90")), (g2, arc_cpu_solver.apply_d4(g2, "rot90"))]
    t_in = [[1, 0], [2, 3]]
    res = arc_cpu_solver.solve_arc_cpu(pairs, t_in)
    assert res is not None and res["rule"] == "d4_rot90"
    assert res["output"] == arc_cpu_solver.apply_d4(t_in, "rot90")

    # Color remap
    pairs_remap = [([[1, 2], [2, 1]], [[3, 4], [4, 3]])]
    res_remap = arc_cpu_solver.solve_arc_cpu(pairs_remap, [[2, 1], [1, 1]])
    assert res_remap is not None and res_remap["rule"] == "color_remap"
    assert res_remap["output"] == [[4, 3], [3, 3]]

    # Upscale 2x
    res_up = arc_cpu_solver.solve_arc_cpu([([[1, 2]], [[1, 1, 2, 2], [1, 1, 2, 2]])], [[3]])
    assert res_up is not None and res_up["rule"] == "upscale_2"
    assert res_up["output"] == [[3, 3], [3, 3]]

    # BBox crop non-zero
    crop_in = [[0, 0, 0, 0], [0, 2, 3, 0], [0, 0, 4, 0]]
    crop_out = [[2, 3], [0, 4]]
    res_crop = arc_cpu_solver.solve_arc_cpu([(crop_in, crop_out)], [[0, 5, 0], [0, 6, 0]])
    assert res_crop is not None and res_crop["output"] == [[5], [6]]

    # Ambiguity abstention: symmetric training pair matches both d4_id and d4_rot180/fliph/flipv,
    # which DISAGREE on asymmetric test_input.
    sym = [[1, 1], [1, 1]]
    res_amb = arc_cpu_solver.solve_arc_cpu([(sym, sym)], [[1, 2], [3, 4]])
    assert res_amb is None
