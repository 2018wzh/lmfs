"""Single source of truth for LMFS 2026 task prefixes, formatting, and lossless parsers.

Both training data generation (Track A / Teammate) and online inference (Track B / Harness)
MUST import this module to guarantee zero train-serve skew.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

# Stable prefixes represented cleanly in existing vocab (no tokenizer/embedding expansion).
PREFIXES: dict[str, str] = {
    "poem": "[POEM]",
    "picture": "[PICTURE]",
    "riddle": "[RIDDLE]",
    "math": "[MATH]",
    "math_calc": "[CALC]",
    "math_choice": "[CHOICE]",
    "cast": "[CAST]",
    "pick": "[PICK]",
    "arc_grid": "[GRID]",
    "arc_program": "[PROGRAM]",
    "code": "[CODE]",
    "code_test": "[TEST]",
    "object_guess": "[GUESS]",
    "object_ask": "[ASK]",
    "check": "[CHECK]",
    "zoom": "[ZOOM]",
}

VALID_KINDS: frozenset[str] = frozenset(
    {"arc", "picture", "poem", "riddle", "math", "code", "cast", "object"}
)

VALID_PREFIX_VALUES: frozenset[str] = frozenset(PREFIXES.values())

CAST_LABELS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H", "I")
MATH_CHOICE_LABELS: tuple[str, ...] = ("A", "B", "C", "D")
PICK_LABELS: tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "7", "8", "9")
CAST_MASK_HEX: str = "#142236"
CAST_MASK_RGB: tuple[int, int, int] = (0x14, 0x22, 0x36)

# Frozen IDs are checkpoint-specific to Qwen3.5-4B-Base.
ANSWER_TRIGGER = "答案："
QWEN35_TOKEN_IDS = {
    "cast": tuple(range(32, 41)),
    "math_choice": tuple(range(32, 36)),
    "pick": tuple(range(16, 25)),
}
DISCRIMINATIVE_LABELS = {"[CAST]": CAST_LABELS, "[PICK]": PICK_LABELS, "[CHOICE]": MATH_CHOICE_LABELS}


def assert_label_boundary(tokenizer, prompt, labels, token_ids):
    """Check the entire prompt/label boundary using the checkpoint tokenizer."""
    assert prompt.endswith(ANSWER_TRIGGER), "Prompt must end exactly with ANSWER_TRIGGER"
    assert len(labels) == len(token_ids) and labels, "Label/ID count mismatch"
    prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)
    for label, tid in zip(labels, token_ids):
        assert tokenizer.encode(label, add_special_tokens=False) == [tid], "Label token ID mismatch"
        assert tokenizer.encode(prompt + label, add_special_tokens=False) == prefix_ids + [tid], "Unstable label boundary"


def _prompt(kind: str, body: str, *, discriminate: bool = False) -> str:
    prompt = PREFIXES[kind] + "\n" + body.strip()
    if discriminate:
        prompt = prompt.removesuffix(ANSWER_TRIGGER).rstrip() + "\n" + ANSWER_TRIGGER
    return prompt


def build_cast_prompt(raw_prompt: str, candidates: Sequence[str] | None = None,
                      excluded: Iterable[str] = ()) -> str:
    names = parse_cast_candidates(raw_prompt) if candidates is None else candidates
    choices, _ = format_cast_choices(names, excluded)
    # Retain the visible question context while replacing the original candidate list.
    body = re.split(r"候选名单[:：]", raw_prompt, maxsplit=1)[0].strip()
    return _prompt("cast", body + "\n候选名单：\n" + choices + "\n仅输出一个 A-I 字母。", discriminate=True)


def build_pick_prompt(raw_prompt: str, available: Sequence[int] = tuple(range(1, 10))) -> str:
    if not available or len(set(available)) != len(available) or any(type(v) is not int or not 1 <= v <= 9 for v in available):
        raise ValueError("Invalid available tiles")
    return _prompt("pick", raw_prompt + "\n可选格：" + "、".join(map(str, available)) + "\n仅输出一个格子编号。", discriminate=True)


def build_math_choice_prompt(raw_prompt: str, hint: str = "") -> str:
    body = raw_prompt.split("\n请按题意求解", 1)[0]
    return _prompt("math_choice", body + ("\n" + hint if hint else "") + "\n仅输出一个 A-D 字母。", discriminate=True)


def build_math_calc_prompt(raw_prompt: str) -> str:
    import os
    if os.getenv("V10_DEFAULT") == "1" and os.getenv("V10_MATH_CLEAN") == "1":
        raw_prompt += "\n优先用 fractions.Fraction 或整数精确运算，最后将 result 写成整数或干净的小数，避免浮点尾差。"
    return (
        f"{PREFIXES['math_calc']}\n{raw_prompt}\n"
        "用 Python 标准库写可执行计算脚本，最后一行是数值表达式或 result 变量，只输出代码。"
    )


def build_poem_prompt(raw_prompt: str) -> str:
    skeleton = extract_poem_skeleton(raw_prompt)
    if not skeleton.missing_count:
        raise ValueError("Poem prompt has no blanks")
    return _prompt("poem", f"《诗经》填空。请按原序输出缺失汉字（共{skeleton.missing_count}字），不要标点和已知句。\n" + "\n".join(skeleton.body_lines))


def build_arc_grid_prompt(raw_prompt: str) -> str:
    body = compact_arc_prompt(raw_prompt).replace("JSON 二维数字矩阵", "紧凑数字网格")
    return _prompt("arc_grid", body)


def build_arc_program_prompt(raw_prompt: str) -> str:
    body = compact_arc_prompt(raw_prompt).replace("只返回测试输入对应的 JSON 二维数字矩阵。", "")
    return _prompt("arc_program", body + "\n仅输出 Python transform(grid) 函数。")


def _code_signature(raw_prompt: str):
    match = re.search(r"(?m)^\s*(def [^\n]+:\s*)\Z", raw_prompt.rstrip())
    if not match:
        raise ValueError("Missing final function signature")
    signature = match.group(1).strip()
    function = ast.parse(signature + "\n    pass").body[0]
    if not isinstance(function, ast.FunctionDef):
        raise ValueError("Invalid function signature")
    return raw_prompt[:match.start()].rstrip(), signature, function.name


def build_code_prompt(raw_prompt: str) -> str:
    description, signature, _ = _code_signature(raw_prompt)
    return _prompt("code", description + "\n\n要求实现的函数签名：\n" + signature +
                   "\n\n请从头输出完整可执行 Python 源码，保留指定函数名和参数，不要 Markdown、测试或解释。",
                   discriminate=True)


def _isolate_function_block(text: str, name: str) -> str:
    """Keep the full target function body intact; strip only trailing unindented text outside it."""
    lines = text.splitlines()
    def_re = re.compile(rf"^def\s+{re.escape(name)}\s*\(")
    def_idx = next((i for i, ln in enumerate(lines) if def_re.match(ln)), None)
    if def_idx is None:
        return text.rstrip()
    end_idx = len(lines)
    for i in range(def_idx + 1, len(lines)):
        ln = lines[i]
        stripped = ln.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        if ln[0] not in " \t":
            # First unindented non-comment line after the function header ends the body.
            end_idx = i
            break
    return "\n".join(lines[:end_idx]).rstrip()


def _strip_trailing_toplevel_non_code(text: str, name: str) -> tuple[str, bool]:
    """If full text parses, strip trailing top-level asserts/calls/main guards after target def."""
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return text, False
    targets = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if not targets:
        return text, False
    last = targets[-1].end_lineno
    for node in tree.body:
        if node.lineno <= last:
            continue
        if isinstance(node, (ast.Assert, ast.Expr, ast.If)) or (
            isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call)
        ):
            return "\n".join(lines[:node.lineno - 1]).rstrip(), True
    return text.rstrip(), True


def extract_code_submission_with_meta(raw_text: str, raw_prompt: str) -> tuple[str, bool, bool]:
    """Isolate executable source WITHOUT deleting indented lines inside a function body.

    Returns ``(code, raw_ast_valid, submitted_ast_valid)``.
    """
    _, signature, name = _code_signature(raw_prompt)
    text = raw_text.strip("\r\n")
    fenced = re.search(r"(?m)^\s*```(?:python|py)?[ \t]*\r?\n", text)
    if fenced:
        text = text[fenced.end():].split("```", 1)[0].rstrip("\r\n")
    text = re.sub(r"^答案[：:][ \t]*\r?\n?", "", text).lstrip("\r\n")
    if text and text[0] in " \t":
        text = signature + "\n" + text
    if not text.strip():
        return "", False, False

    cleaned, full_ok = _strip_trailing_toplevel_non_code(text, name)
    if full_ok:
        return cleaned, True, True

    # Full text failed AST parsing. Strip ONLY unindented trailing prose/tests outside
    # the target function; NEVER trim indented lines inside the function body.
    isolated = _isolate_function_block(text, name)
    try:
        iso_tree = ast.parse(isolated)
    except (SyntaxError, ValueError):
        return isolated, False, False
    has_target = any(isinstance(node, ast.FunctionDef) and node.name == name for node in iso_tree.body)
    if not has_target:
        return isolated, False, False
    return isolated, True, True


def extract_code_submission(raw_text: str, raw_prompt: str) -> str:
    """Preserve indentation and isolate the executable source using the public signature."""
    code, _, _ = extract_code_submission_with_meta(raw_text, raw_prompt)
    return code


def build_riddle_prompt(raw_prompt: str) -> str:
    return _prompt("riddle", raw_prompt)


def build_picture_prompt(raw_prompt: str) -> str:
    return _prompt("picture", raw_prompt)


# ---------------------------------------------------------------------------
# ARC lossless compact grid codec: [[1, 1, 0], [2, 3, 3]] <-> "110\n233"
# ---------------------------------------------------------------------------

def grid_to_compact(grid: Sequence[Sequence[int]]) -> str:
    """Serialize a 2D integer grid (values 0..9) into compact digit lines."""
    if not grid:
        raise ValueError("Empty ARC grid")
    width = len(grid[0])
    if width == 0:
        raise ValueError("ARC grid has empty row")
    rows: list[str] = []
    for row in grid:
        if len(row) != width:
            raise ValueError("Ragged ARC grid")
        chars: list[str] = []
        for val in row:
            if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 9):
                raise ValueError(f"ARC cell value must be int in 0..9, got {val!r}")
            chars.append(str(val))
        rows.append("".join(chars))
    return "\n".join(rows)


def compact_to_grid(text: str) -> list[list[int]]:
    """Parse compact digit lines (or fallback JSON 2D grid) back into a 2D int matrix."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty ARC output")
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if (
            not isinstance(parsed, list)
            or not parsed
            or not all(isinstance(r, list) and r for r in parsed)
        ):
            raise ValueError("Invalid JSON 2D grid")
        grid_to_compact(parsed)
        return parsed

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    grid_rows: list[list[int]] = []
    for ln in lines:
        if not re.fullmatch(r"[0-9]+", ln):
            raise ValueError(f"Invalid compact grid line: {ln!r}")
        grid_rows.append([int(ch) for ch in ln])
    if not grid_rows:
        raise ValueError("No grid rows parsed")
    width = len(grid_rows[0])
    if any(len(r) != width for r in grid_rows):
        raise ValueError("Ragged compact grid")
    return grid_rows


def grid_to_official_json(grid: Sequence[Sequence[int]]) -> str:
    """Format a 2D int grid as the official arena JSON string."""
    return json.dumps([list(map(int, r)) for r in grid], separators=(", ", ": "))


def compact_arc_prompt(raw_prompt: str) -> str:
    """Replace JSON 2D matrices inside an ARC prompt with compact digit blocks."""
    matrix_re = re.compile(r"\[\s*\[[\d,\s\[\]]+\]\s*\]")

    def _repl(match: re.Match[str]) -> str:
        try:
            mat = json.loads(match.group(0))
            return grid_to_compact(mat)
        except Exception:
            return match.group(0)

    return matrix_re.sub(_repl, raw_prompt)


# ---------------------------------------------------------------------------
# Poem skeleton parser & deterministic reconstructor (model outputs ONLY missing chars)
# ---------------------------------------------------------------------------

UNDERSCORE_CHARS = frozenset({"＿", "_"})


@dataclass(frozen=True)
class PoemSkeleton:
    body_lines: tuple[str, ...]
    missing_count: int
    has_prefix_blanks: bool
    has_suffix_blanks: bool


def extract_poem_skeleton(raw_prompt: str) -> PoemSkeleton:
    """Extract the poem body lines containing blanks/verses from a poem prompt."""
    lines = [ln.strip() for ln in raw_prompt.splitlines() if ln.strip() and ln.strip() not in ("[POEM]", ANSWER_TRIGGER)]
    body: list[str] = []
    for ln in lines:
        if ln.startswith("《诗经》") or "请按原序" in ln or "只输出诗文" in ln:
            continue
        body.append(ln)
    if not body:
        body = lines
    full_body = "\n".join(body)
    missing = sum(1 for ch in full_body if ch in UNDERSCORE_CHARS)
    first_blank = next((i for i, ch in enumerate(full_body) if ch in UNDERSCORE_CHARS), -1)
    last_blank = max((i for i, ch in enumerate(full_body) if ch in UNDERSCORE_CHARS), default=-1)
    non_blank_indices = [
        i for i, ch in enumerate(full_body)
        if ch not in UNDERSCORE_CHARS and not ch.isspace() and "\u4e00" <= ch <= "\u9fff"
    ]
    has_prefix_blanks = bool(non_blank_indices and first_blank != -1 and first_blank < min(non_blank_indices))
    has_suffix_blanks = bool(non_blank_indices and last_blank != -1 and last_blank > max(non_blank_indices))
    return PoemSkeleton(
        body_lines=tuple(body),
        missing_count=missing,
        has_prefix_blanks=has_prefix_blanks,
        has_suffix_blanks=has_suffix_blanks,
    )


def strip_non_cjk(text: str) -> str:
    """Keep only CJK Unified Ideographs (including Extension A/B common ShiJing chars)."""
    return "".join(
        ch for ch in text
        if ("\u4e00" <= ch <= "\u9fff") or ("\u3400" <= ch <= "\u4dbf") or ("\U00020000" <= ch <= "\U0002a6df")
    )


def reconstruct_poem(raw_prompt: str, missing_chars: str) -> str:
    """Splice model-generated missing Hanzi back into the exact prompt skeleton."""
    skel = extract_poem_skeleton(raw_prompt)
    clean_chars = strip_non_cjk(missing_chars)
    if len(clean_chars) != skel.missing_count:
        raise ValueError(
            f"Missing-char length mismatch: expected {skel.missing_count}, got {len(clean_chars)}"
        )
    idx = 0
    out_lines: list[str] = []
    for ln in skel.body_lines:
        buf: list[str] = []
        for ch in ln:
            if ch in UNDERSCORE_CHARS:
                buf.append(clean_chars[idx])
                idx += 1
            else:
                buf.append(ch)
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


# ---------------------------------------------------------------------------
# Cast 9-way single-token index helpers (A-I)
# ---------------------------------------------------------------------------

_CANDIDATE_LINE_RE = re.compile(r"候选名单[:：]\s*([^\n。]+)")


def parse_cast_candidates(raw_prompt: str) -> list[str]:
    """Extract the ordered list of 9 candidate character names from a cast prompt."""
    menu = re.search(r"候选名单[:：][ \t]*\n((?:[A-I][ \t]+[^\n]+\n?){9})", raw_prompt)
    if menu:
        lines = menu.group(1).splitlines()
        labels = tuple(line[0] for line in lines)
        names = [line[2:].strip().removesuffix("（已排除）") for line in lines]
        if labels != CAST_LABELS or len(set(names)) != 9:
            raise ValueError("Invalid ordered cast menu")
        return names
    m = _CANDIDATE_LINE_RE.search(raw_prompt)
    if not m:
        raise ValueError("Could not locate '候选名单：' in cast prompt")
    raw_list = m.group(1).strip()
    names = [item.strip() for item in re.split(r"[、,，]+", raw_list) if item.strip()]
    if len(names) != 9 or len(set(names)) != 9:
        raise ValueError(f"Expected 9 distinct cast candidates, parsed {len(names)}")
    return names


def format_cast_choices(candidates: Sequence[str], excluded: Iterable[str] = ()) -> tuple[str, dict[str, str]]:
    """Build single-token A..I candidate menu and return (formatted_block, label_to_name)."""
    if len(candidates) != len(CAST_LABELS) or len(set(candidates)) != len(CAST_LABELS):
        raise ValueError(f"Expected nine distinct cast candidates: {len(candidates)}")
    excluded_set = set(excluded)
    mapping: dict[str, str] = {}
    lines: list[str] = []
    for label, name in zip(CAST_LABELS, candidates):
        mapping[label] = name
        tag = "（已排除）" if name in excluded_set else ""
        lines.append(f"{label} {name}{tag}")
    return "\n".join(lines), mapping


def resolve_cast_label(label: str, mapping: dict[str, str]) -> str:
    """Resolve a single-token choice label A..I back to the exact official candidate name."""
    key = label
    if key not in mapping:
        raise ValueError(f"Invalid cast label {label!r}; valid={sorted(mapping)}")
    return mapping[key]


# ---------------------------------------------------------------------------
# Code & Math output normalizers
# ---------------------------------------------------------------------------

def strip_markdown_fences(text: str) -> str:
    """Remove surrounding triple-backtick fences if present while preserving indentation."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip("\n")
        return "\n".join(lines[1:]).strip("\n")
    return s


def normalize_math_choice(text: str) -> str:
    """Extract single A/B/C/D choice letter."""
    m = re.search(r"\b([ABCD])\b", text.strip().upper())
    if not m:
        raise ValueError(f"Cannot parse A/B/C/D choice from {text!r}")
    return m.group(1)


def normalize_numeric_answer(text: str) -> str:
    """Normalize numeric string output (strip trailing .0 when integer)."""
    s = text.strip().replace(",", "")
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        raise ValueError(f"No numeric answer found in {text!r}")
    val_str = m.group(0)
    if "." in val_str:
        val_str = val_str.rstrip("0").rstrip(".")
    return val_str or "0"
