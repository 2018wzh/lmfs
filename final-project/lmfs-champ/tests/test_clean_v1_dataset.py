"""Unit tests for train/clean_v1_dataset.py deterministic cleaning and V1+V2 merging."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train.clean_v1_dataset import (
    _copy_or_link_image,
    _resolve_namespaced_image_target,
    check_clean_rule,
    clean_and_merge,
    sha256_file,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _make_image(path: Path, color: tuple[int, int, int] = (20, 40, 80)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color).save(path, "PNG")


def test_clean_rules_code_math_arc() -> None:
    # Code: template pollution & syntax error
    assert (
        check_clean_rule(
            "code",
            {"prefix": "[CODE]", "prompt": "[CODE]\nfoo", "target": "def f(pos):\n    hits=set(pos)\n    return len(hits)"},
        )
        == "code_hits_set_pos_template"
    )
    assert (
        check_clean_rule(
            "code",
            {"prefix": "[CODE]", "prompt": "[CODE]\nfoo", "target": "def f(pos):\n    hits = set(pos)\n    return len(hits)"},
        )
        == "code_hits_set_pos_template"
    )
    assert (
        check_clean_rule(
            "code",
            {"prefix": "[CODE]", "prompt": "[CODE]\nfoo", "target": "def f(x):\n    return (x + 1"},
        )
        == "code_ast_syntax_error"
    )
    assert (
        check_clean_rule(
            "code",
            {"prefix": "[CODE]", "prompt": "[CODE]\nfoo", "target": "def f(x):\n    return x + 1"},
        )
        is None
    )

    # Math: blind int truncation vs explicit rounding request vs undefined mean() vs syntax error
    assert (
        check_clean_rule(
            "math",
            {"prefix": "[CALC]", "prompt": "[CALC]\n求 7 除以 2 的值", "target": "result = 7 / 2\nprint(int(result))"},
        )
        == "math_blind_int_truncation"
    )
    assert (
        check_clean_rule(
            "math",
            {"prefix": "[CALC]", "prompt": "[CALC]\n求 7 除以 2 的结果，保留整数", "target": "result = 7 / 2\nprint(int(result))"},
        )
        is None
    )
    assert (
        check_clean_rule(
            "math",
            {"prefix": "[CALC]", "prompt": "[CALC]\n求平均值", "target": "result = mean([1, 2, 3])"},
        )
        == "math_undefined_mean"
    )
    assert (
        check_clean_rule(
            "math",
            {"prefix": "[CALC]", "prompt": "[CALC]\n求平均值", "target": "from statistics import mean\nresult = mean([1, 2, 3])"},
        )
        is None
    )
    assert (
        check_clean_rule(
            "math",
            {"prefix": "[CALC]", "prompt": "[CALC]\n计算", "target": "result = (1 + 2"},
        )
        == "math_calc_ast_syntax_error"
    )

    # ARC: degenerate double-flip & syntax error
    bad_arc = (
        "def first(g):\n"
        "    return [row[::-1] for row in g]\n"
        "def second(g):\n"
        "    return [row[::-1] for row in g]\n"
        "def transform(g):\n"
        "    return second(first(g))\n"
    )
    assert (
        check_clean_rule("arc", {"prefix": "[PROGRAM]", "prompt": "[PROGRAM]\narc", "target": bad_arc})
        == "arc_degenerate_double_flip"
    )
    good_arc = (
        "def first(g):\n"
        "    return [row[::-1] for row in g]\n"
        "def second(g):\n"
        "    return g[::-1]\n"
        "def transform(g):\n"
        "    return second(first(g))\n"
    )
    assert check_clean_rule("arc", {"prefix": "[PROGRAM]", "prompt": "[PROGRAM]\narc", "target": good_arc}) is None
    assert (
        check_clean_rule("arc", {"prefix": "[PROGRAM]", "prompt": "[PROGRAM]\narc", "target": "def transform(g): return ("})
        == "arc_program_ast_syntax_error"
    )


def test_dry_run_and_merge_v1_v2(tmp_path: Path) -> None:
    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    out_dir = tmp_path / "merged"

    _make_image(v1_dir / "images" / "pic1.png", (10, 20, 30))
    _make_image(v2_dir / "images" / "pic2.png", (50, 60, 70))

    _write_jsonl(
        v1_dir / "code.jsonl",
        [
            {"id": "c1", "kind": "code", "prefix": "[CODE]", "image": "", "prompt": "[CODE]\n返回一个整数的平方。", "target": "def sq(x):\n    return x * x"},
            {"id": "c2", "kind": "code", "prefix": "[CODE]", "image": "", "prompt": "[CODE]\n统计位置。", "target": "def f(pos):\n    hits = set(pos)\n    return len(hits)"},
        ],
    )
    _write_jsonl(
        v1_dir / "math.jsonl",
        [
            {"id": "m1", "kind": "math", "prefix": "[CALC]", "image": "", "prompt": "[CALC]\n计算 5 除以 2。", "target": "result = 5 / 2\nresult = int(result)"},
            {"id": "m2", "kind": "math", "prefix": "[CALC]", "image": "", "prompt": "[CALC]\n计算 5 除以 2 并四舍五入。", "target": "result = 5 / 2\nround(result)"},
        ],
    )
    _write_jsonl(
        v1_dir / "picture.jsonl",
        [
            {"id": "p1", "kind": "picture", "prefix": "[PICTURE]", "image": "images/pic1.png", "prompt": "[PICTURE]\n这是什么颜色的方块？", "target": "深蓝"},
        ],
    )
    _write_jsonl(
        v2_dir / "picture.jsonl",
        [
            {"id": "p2", "kind": "picture", "prefix": "[PICTURE]", "image": "images/pic2.png", "prompt": "[PICTURE]\n这是第二种方块吗？", "target": "是"},
        ],
    )

    # Dry-run writes nothing
    dry = clean_and_merge(v1_dir, dry_run=True)
    assert dry["mode"] == "dry_run"
    assert dry["summary"]["total_input"] == 5
    assert dry["summary"]["total_kept"] == 3
    assert dry["summary"]["total_dropped"] == 2
    assert dry["summary"]["dropped_rule_counts"] == {
        "code_hits_set_pos_template": 1,
        "math_blind_int_truncation": 1,
    }
    assert not out_dir.exists()

    # Refuse writing inside v1_dir
    with pytest.raises(ValueError, match="Refusing to write"):
        clean_and_merge(v1_dir, out_dir=v1_dir / "sub")

    # Clean + merge V1 and V2
    report = clean_and_merge(v1_dir, v2_dir=v2_dir, out_dir=out_dir)
    assert report["mode"] == "write"
    assert report["summary"]["total_input"] == 6
    assert report["summary"]["total_kept"] == 4
    assert report["summary"]["v2_kept_added"] == 1
    assert report["summary"]["leakage_error_count"] == 0
    assert (out_dir / "code.jsonl").exists()
    assert (out_dir / "picture.jsonl").exists()
    assert (out_dir / "images" / "v1" / "pic1.png").exists()
    assert (out_dir / "images" / "v2" / "pic2.png").exists()
    assert report["summary"]["image_reference_count"] == 2
    assert report["summary"]["unique_image_sha256_count"] == 2
    assert report["summary"]["images_copied"] == 2
    assert report["output_files"]["picture.jsonl"]["count"] == 2
    assert len(report["output_files"]["picture.jsonl"]["sha256"]) == 64


def test_source_namespaced_image_collision_isolated(tmp_path: Path) -> None:
    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    out_dir = tmp_path / "merged"

    v1_img = v1_dir / "images" / "cast" / "00001.png"
    v2_img = v2_dir / "images" / "cast" / "00001.png"
    _make_image(v1_img, (200, 10, 10))
    _make_image(v2_img, (10, 10, 200))
    v1_sha = sha256_file(v1_img)
    v2_sha = sha256_file(v2_img)
    assert v1_sha != v2_sha

    _write_jsonl(
        v1_dir / "cast.jsonl",
        [
            {"id": "v1_cast_1", "kind": "picture", "prefix": "[PICTURE]", "image": "images/cast/00001.png", "prompt": "[PICTURE]\n红色图像中出现了什么人物？", "target": "A"},
        ],
    )
    _write_jsonl(
        v2_dir / "cast.jsonl",
        [
            {"id": "v2_cast_1", "kind": "picture", "prefix": "[PICTURE]", "image": "images/cast/00001.png", "prompt": "[PICTURE]\n蓝色图像中出现了什么人物？", "target": "B"},
            {"id": "v2_cast_2", "kind": "picture", "prefix": "[PICTURE]", "image": "images/cast/00001.png", "prompt": "[PICTURE]\n蓝色图像里的角色是谁？", "target": "C"},
        ],
    )

    report = clean_and_merge(v1_dir, v2_dir=v2_dir, out_dir=out_dir)
    assert report["summary"]["total_kept"] == 3
    assert report["summary"]["image_reference_count"] == 3
    assert report["summary"]["images_copied"] == 2
    assert report["summary"]["unique_image_sha256_count"] == 2

    dst_v1 = out_dir / "images" / "v1" / "cast" / "00001.png"
    dst_v2 = out_dir / "images" / "v2" / "cast" / "00001.png"
    assert dst_v1.exists() and dst_v2.exists()
    assert sha256_file(dst_v1) == v1_sha
    assert sha256_file(dst_v2) == v2_sha

    rows = [json.loads(line) for line in (out_dir / "cast.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["image"] for r in rows] == [
        "images/v1/cast/00001.png",
        "images/v2/cast/00001.png",
        "images/v2/cast/00001.png",
    ]


def test_copy_image_conflict_and_path_traversal(tmp_path: Path) -> None:
    src_a = tmp_path / "a.png"
    src_b = tmp_path / "b.png"
    dst = tmp_path / "out" / "same.png"
    _make_image(src_a, (1, 2, 3))
    _make_image(src_b, (4, 5, 6))

    sha_a, wrote_first = _copy_or_link_image(src_a, dst)
    assert wrote_first is True
    sha_a2, wrote_second = _copy_or_link_image(src_a, dst)
    assert wrote_second is False
    assert sha_a == sha_a2

    with pytest.raises(ValueError, match="Image hash conflict"):
        _copy_or_link_image(src_b, dst)

    with pytest.raises(ValueError, match="Absolute image path"):
        _resolve_namespaced_image_target("/etc/passwd.png", "v1")
    with pytest.raises(ValueError, match="Path traversal"):
        _resolve_namespaced_image_target("images/../secret.png", "v2")


def test_drop_v1_arc_program_keeps_v1_grid_and_v2_program(tmp_path: Path) -> None:
    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    out_dir = tmp_path / "merged"

    good_prog = "def transform(g):\n    return [row[::-1] for row in g]\n"
    _write_jsonl(
        v1_dir / "arc.jsonl",
        [
            {"id": "v1_arc_prog_1", "kind": "arc", "prefix": "[PROGRAM]", "image": "", "prompt": "[PROGRAM]\n把输入网格左右翻转。", "target": good_prog},
            {"id": "v1_arc_grid_1", "kind": "arc", "prefix": "[GRID]", "image": "", "prompt": "[GRID]\n输出变换后的网格。", "target": "[[1, 0], [0, 1]]"},
        ],
    )
    _write_jsonl(
        v2_dir / "arc.jsonl",
        [
            {"id": "v2_arc_prog_1", "kind": "arc", "prefix": "[PROGRAM]", "image": "", "prompt": "[PROGRAM]\n把网格每行逆序排列得到新网格。", "target": good_prog},
        ],
    )

    report = clean_and_merge(v1_dir, v2_dir=v2_dir, out_dir=out_dir, drop_v1_arc_program=True)
    assert report["summary"]["total_input"] == 3
    assert report["summary"]["total_kept"] == 2
    assert report["summary"]["total_dropped"] == 1
    assert report["summary"]["dropped_rule_counts"] == {"v1_arc_program_template_replaced_by_v2": 1}

    kept_ids = [json.loads(line)["id"] for line in (out_dir / "arc.jsonl").read_text(encoding="utf-8").splitlines()]
    assert kept_ids == ["v1_arc_grid_1", "v2_arc_prog_1"]
