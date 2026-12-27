"""Shared helpers for W8 ARC & Code data factories.

Designed to work both inside the repo (importing contracts.prompt_protocol directly)
and standalone when synced to a remote host (e.g. RTX3090x2:/tmp/lmfs-w8-data/).
"""
from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

# Make repo root importable when running inside lmfs-champ/
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from contracts.prompt_protocol import (
        ANSWER_TRIGGER,
        build_arc_grid_prompt,
        build_arc_program_prompt,
        build_code_prompt,
        grid_to_compact,
    )
    HAS_CONTRACTS = True
except ImportError:
    HAS_CONTRACTS = False
    ANSWER_TRIGGER = "答案："

    def grid_to_compact(grid: Sequence[Sequence[int]]) -> str:
        if not grid or not grid[0]:
            raise ValueError("Empty ARC grid")
        width = len(grid[0])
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

    def _compact_arc_prompt(raw_prompt: str) -> str:
        matrix_re = re.compile(r"\[\s*\[[\d,\s\[\]]+\]\s*\]")

        def _repl(match: re.Match[str]) -> str:
            try:
                mat = json.loads(match.group(0))
                return grid_to_compact(mat)
            except Exception:
                return match.group(0)

        return matrix_re.sub(_repl, raw_prompt)

    def build_arc_grid_prompt(raw_prompt: str) -> str:
        body = _compact_arc_prompt(raw_prompt).replace("JSON 二维数字矩阵", "紧凑数字网格")
        return "[GRID]\n" + body.strip()

    def build_arc_program_prompt(raw_prompt: str) -> str:
        body = _compact_arc_prompt(raw_prompt).replace("只返回测试输入对应的 JSON 二维数字矩阵。", "")
        return "[PROGRAM]\n" + (body + "\n仅输出 Python transform(grid) 函数。").strip()

    def build_code_prompt(raw_prompt: str) -> str:
        match = re.search(r"(?m)^\s*(def [^\n]+:\s*)\Z", raw_prompt.rstrip())
        if not match:
            raise ValueError("Missing final function signature")
        signature = match.group(1).strip()
        description = raw_prompt[: match.start()].rstrip()
        body = (
            description
            + "\n\n要求实现的函数签名：\n"
            + signature
            + "\n\n请从头输出完整可执行 Python 源码，保留指定函数名和参数，不要 Markdown、测试或解释。"
        )
        return "[CODE]\n" + body.strip().removesuffix(ANSWER_TRIGGER).rstrip() + "\n" + ANSWER_TRIGGER


ALLOWED_MODULES = frozenset(
    "math cmath collections itertools functools operator heapq re bisect string "
    "statistics fractions decimal typing random array copy datetime numbers".split()
)

_SAFE_BUILTINS = frozenset(
    {
        "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "frozenset",
        "int", "isinstance", "len", "list", "map", "max", "min", "ord", "chr", "pow",
        "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
        "True", "False", "None", "ValueError", "TypeError", "IndexError", "KeyError",
    }
)


def check_ast_compliance(code: str) -> str | None:
    """Mirror harness.sandbox.check_ast_compliance without requiring harness import."""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_") and node.attr != "__add__":
                raise PermissionError("私有属性访问需人工核验")
            if isinstance(node, ast.Import):
                if any(alias.name not in ALLOWED_MODULES for alias in node.names):
                    raise ImportError("仅支持常用标准库和显式导入，请人工核验")
            if isinstance(node, ast.ImportFrom):
                if node.level or node.module not in ALLOWED_MODULES or any(
                    alias.name.startswith("_") or alias.name == "*" for alias in node.names
                ):
                    raise ImportError("仅支持常用标准库和显式导入，请人工核验")
    except (SyntaxError, PermissionError, ImportError) as exc:
        return f"{type(exc).__name__} {exc}"
    return None


def strip_think_and_fences(text: str) -> str:
    """Strip any <think>...</think> blocks and surrounding markdown code fences."""
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:python|py|json)?[ \t]*\r?\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
        return "\n".join(lines[1:]).strip()
    return s


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from an LLM response."""
    cleaned = strip_think_and_fences(text)
    if cleaned.startswith("{"):
        return json.loads(cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError("No JSON object found in model output")


def normalize_ast_skeleton(code: str) -> tuple[str, str]:
    """Compute a variable-name-invariant AST skeleton and its SHA-256 hex digest."""
    tree = ast.parse(code)

    class _Normalizer(ast.NodeTransformer):
        def __init__(self) -> None:
            self.var_map: dict[str, str] = {}
            self.fn_map: dict[str, str] = {}

        def _strip_docstring(self, body: list[ast.stmt]) -> list[ast.stmt]:
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                return body[1:]
            return body

        def _norm_var(self, name: str) -> str:
            if name in _SAFE_BUILTINS or name in ALLOWED_MODULES:
                return name
            if name not in self.var_map:
                self.var_map[name] = f"v{len(self.var_map)}"
            return self.var_map[name]

        def visit_Module(self, node: ast.Module) -> ast.AST:
            node.body = self._strip_docstring(node.body)
            return self.generic_visit(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            node.body = self._strip_docstring(node.body)
            if node.name not in self.fn_map:
                self.fn_map[node.name] = f"f{len(self.fn_map)}"
            node.name = self.fn_map[node.name]
            return self.generic_visit(node)

        def visit_arg(self, node: ast.arg) -> ast.AST:
            node.arg = self._norm_var(node.arg)
            node.annotation = None
            return node

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in self.fn_map:
                node.id = self.fn_map[node.id]
            else:
                node.id = self._norm_var(node.id)
            return node

        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            # Keep small structural constants (0, 1, -1, None, bools, empty str) distinct;
            # collapse arbitrary ints/strings to type tags for stronger skeleton dedup.
            if isinstance(node.value, bool) or node.value is None:
                return node
            if isinstance(node.value, int) and node.value in (-1, 0, 1, 2):
                return node
            if isinstance(node.value, str) and node.value == "":
                return node
            return ast.copy_location(ast.Constant(value=f"<{type(node.value).__name__}>"), node)

    norm_tree = _Normalizer().visit(tree)
    ast.fix_missing_locations(norm_tree)
    dump = ast.dump(norm_tree, annotate_fields=True, include_attributes=False)
    digest = hashlib.sha256(dump.encode("utf-8")).hexdigest()
    return dump, digest


def has_banned_arc_wrapper(code: str) -> str | None:
    """Reject nested `def first` / `def second` template wrappers."""
    if re.search(r"\bdef\s+(first|second)\s*\(", code):
        return "banned_wrapper_def_first_second"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax_error:{exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {"first", "second"}:
            return f"banned_wrapper_fn_{node.name}"
    return None


def _has_unused_simple_locals(tree: ast.AST) -> str | None:
    """Detect clearly unused boilerplate local assignments inside functions."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        assigned: set[str] = set()
        loaded: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                if isinstance(child.ctx, ast.Store):
                    if not child.id.startswith("_"):
                        assigned.add(child.id)
                elif isinstance(child.ctx, ast.Load):
                    loaded.add(child.id)
            elif isinstance(child, ast.AugAssign) and isinstance(child.target, ast.Name):
                loaded.add(child.target.id)
        # Check for boilerplate unused vars assigned inside function body
        # Ignore loop targets assigned via `for x in ...`? Actually keep strict only for
        # plain Assign targets that are never loaded anywhere in the function.
        plain_assigned: set[str] = set()
        for stmt in node.body:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name) and not tgt.id.startswith("_"):
                        plain_assigned.add(tgt.id)
        unused = sorted(plain_assigned - loaded)
        if unused:
            return f"unused_boilerplate_var:{unused[0]}"
    return None


def has_banned_code_pattern(code: str) -> str | None:
    """Reject `hits=set(pos)`, markdown fences, `<think>`, and unused boilerplate vars."""
    if "```" in code:
        return "markdown_fence_present"
    if "<think>" in code or "</think>" in code:
        return "think_tag_present"
    if re.search(r"\bhits\s*=\s*set\s*\(\s*pos\s*\)", code):
        return "banned_hits_set_pos"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax_error:{exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Name)
                    and tgt.id == "hits"
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "set"
                    and len(node.value.args) == 1
                    and isinstance(node.value.args[0], ast.Name)
                    and node.value.args[0].id == "pos"
                ):
                    return "banned_hits_set_pos_ast"
    unused_err = _has_unused_simple_locals(tree)
    if unused_err:
        return unused_err
    return None


def validate_grid(grid: Any, min_dim: int = 1, max_dim: int = 20) -> bool:
    """Validate a rectangular 2D list of strict ints in 0..9."""
    if not isinstance(grid, list) or not (min_dim <= len(grid) <= max_dim):
        return False
    if not isinstance(grid[0], list) or not (min_dim <= len(grid[0]) <= max_dim):
        return False
    width = len(grid[0])
    for row in grid:
        if not isinstance(row, list) or len(row) != width:
            return False
        for cell in row:
            if type(cell) is not int or not (0 <= cell <= 9):
                return False
    return True


def is_degenerate_arc_io(pairs: Sequence[tuple[list[list[int]], list[list[int]]]]) -> str | None:
    """Reject trivial identity, single-color constant, or duplicated outputs."""
    if not pairs:
        return "no_pairs"
    unique_inputs: set[str] = set()
    unique_outputs: set[str] = set()
    for inp, out in pairs:
        if not validate_grid(inp) or not validate_grid(out):
            return "invalid_grid_values_or_shape"
        if inp == out:
            return "identity_transform"
        colors = {c for row in out for c in row}
        if len(colors) <= 1:
            return "single_color_degenerate_output"
        unique_inputs.add(json.dumps(inp, separators=(",", ":")))
        unique_outputs.add(json.dumps(out, separators=(",", ":")))
    if len(unique_inputs) < len(pairs):
        return "duplicate_inputs"
    if len(unique_outputs) <= 1:
        return "constant_output_across_inputs"
    return None


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (safe upper bound for BPE)."""
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return int(ascii_chars / 2.8) + non_ascii + 16


def run_isolated_python(payload: dict[str, Any], worker_script: str, timeout_s: float = 3.0) -> dict[str, Any]:
    """Execute a small self-contained Python check script in an isolated subprocess."""
    with tempfile.TemporaryDirectory(prefix="lmfs-w8-sb-") as tmpdir:
        script_path = Path(tmpdir) / "worker.py"
        script_path.write_text(worker_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-X", "utf8", str(script_path)],
                input=json.dumps(payload, ensure_ascii=True),
                capture_output=True,
                text=True,
                encoding="utf-8",
                cwd=tmpdir,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "error": "TimeoutError"}
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:300]
            return {"status": "failed", "error": f"returncode={proc.returncode}:{err}"}
        line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        if not line:
            return {"status": "failed", "error": "empty_stdout"}
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            return {"status": "failed", "error": f"bad_json:{exc}"}


class QEngineClient:
    """Async OpenAI-compatible client enforcing strict concurrency <= 2."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:18080/v1",
        model: str = "qwen4-35b-a3b",
        concurrency: int = 2,
        timeout_s: float = 90.0,
        api_key: str = "EMPTY",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        # Hard safety cap for RTX3090x2 resident QEngine service
        self.concurrency = max(1, min(int(concurrency), 2))
        self.timeout_s = timeout_s
        self.api_key = api_key
        self._sem = asyncio.Semaphore(self.concurrency)

    def _post_sync(self, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.75,
        max_tokens: int = 1600,
    ) -> str:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        async with self._sem:
            resp = await asyncio.to_thread(self._post_sync, body)
        return resp["choices"][0]["message"]["content"]
