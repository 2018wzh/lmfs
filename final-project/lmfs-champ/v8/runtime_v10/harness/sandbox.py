"""Prewarmed practice-check workers, using the arena's computational restrictions.

Like practice/checks.py, this is a checker for model submissions, not an OS
security boundary for hostile Python.
"""

from __future__ import annotations

import ast
import atexit
from collections.abc import Sequence
import concurrent.futures
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ALLOWED_MODULES = frozenset(
    "math cmath collections itertools functools operator heapq re bisect string "
    "statistics fractions decimal typing random array copy datetime numbers".split()
)
MAX_RESPONSE = 65536


def check_ast_compliance(code: str) -> str | None:
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_") and node.attr != "__add__":
                raise PermissionError("私有属性访问需人工核验")
            if isinstance(node, ast.Import):
                if any(alias.name not in ALLOWED_MODULES for alias in node.names):
                    raise ImportError("仅支持常用标准库和显式导入，请人工核验")
            if isinstance(node, ast.ImportFrom):
                if (
                    node.level
                    or node.module not in ALLOWED_MODULES
                    or any(alias.name.startswith("_") or alias.name == "*" for alias in node.names)
                ):
                    raise ImportError("仅支持常用标准库和显式导入，请人工核验")
    except (SyntaxError, PermissionError, ImportError) as exc:
        return f"{type(exc).__name__} {exc}"
    return None


def _source(code):
    code = code.strip()
    if code.startswith("```") and code.endswith("```"):
        return "\n".join(code.splitlines()[1:-1])
    return code


def _test_lines(tests):
    if isinstance(tests, str):
        return [line.strip() for line in tests.splitlines() if line.startswith("assert ")]
    return [
        row
        if isinstance(row, str)
        else row["test"]
        if "test" in row
        else f"assert {row['expression']} == {row['expected']!r}"
        for row in tests
    ]


# Called only by the isolated child, with no project or third-party imports.
def _worker():
    import builtins
    import contextlib
    import io

    if sys.platform.startswith("linux"):
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    modules = {name: __import__(name) for name in sorted(ALLOWED_MODULES)}
    snapshots = {name: vars(module).copy() for name, module in modules.items()}

    def load_module(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in modules or any(n.startswith("_") or n == "*" for n in fromlist or ()):
            raise ImportError("仅支持常用标准库和显式导入，请人工核验")
        return modules[name]

    def guard(event, args):
        if event == "open" or event.startswith(
            ("os.", "socket.", "subprocess.", "ctypes.", "shutil.", "winreg.", "sys.")
        ):
            raise PermissionError("测试只支持计算，不允许文件、进程或网络操作")

    class Capture(io.StringIO):
        def write(self, text):
            super().write(text[: max(0, 800 - self.tell())])
            return len(text)

    safe = {
        k: v
        for k, v in vars(builtins).items()
        if k
        not in {
            "open",
            "eval",
            "exec",
            "compile",
            "input",
            "breakpoint",
            "globals",
            "locals",
            "vars",
            "getattr",
            "setattr",
            "delattr",
            "help",
            "exit",
            "quit",
            "__loader__",
            "__spec__",
        }
    }
    safe["__import__"] = load_module
    sys.addaudithook(guard)

    def reset_modules():
        for name, module in modules.items():
            namespace = vars(module)
            namespace.clear()
            namespace.update(snapshots[name])

    def environment(tree):
        env = {"__name__": "submission", "__builtins__": safe.copy()}
        exec(compile(tree, "submission.py", "exec"), env)
        return env

    def error(exc):
        return type(exc).__name__ + " " + str(exc)[:300]

    def grid(value):
        return (
            isinstance(value, list)
            and bool(value)
            and isinstance(value[0], list)
            and bool(value[0])
            and all(
                isinstance(row, list)
                and len(row) == len(value[0])
                and all(type(cell) is int for cell in row)
                for row in value
            )
        )

    def execute(request):
        code = request["code"]
        violation = check_ast_compliance(code)
        if violation:
            return {"status": "rejected", "error": violation}
        tree = ast.parse(code)
        mode = request["mode"]
        if mode == "code":
            rows = []
            for line in request["tests"]:
                capture = Capture()
                item = dict(test=line, passed=False, actual="", expected="", error="")
                with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
                    try:
                        expr = ast.parse(line).body[0].test
                        assert len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq)
                        env = environment(tree)
                        expected = eval(
                            compile(ast.Expression(expr.comparators[0]), "test", "eval"), env
                        )
                        item["expected"] = repr(expected)[:500]
                        actual = eval(compile(ast.Expression(expr.left), "test", "eval"), env)
                        item["actual"] = repr(actual)[:500]
                        assert actual == expected
                        item["passed"] = True
                    except BaseException as exc:
                        item["error"] = error(exc)
                item["stdout"] = capture.getvalue()[:800]
                rows.append(item)
            return {"status": "done", "cases": rows}
        capture = Capture()
        with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
            if mode == "arc":
                detailed = bool(request.get("detailed", False))
                if not detailed:
                    passed = 0
                    for index, (inp, expected) in enumerate(request["train_pairs"]):
                        actual = environment(tree)["transform"](inp)
                        if not grid(actual) or actual != expected:
                            return {"status": "failed", "passed": passed, "first_failure": index}
                        passed += 1
                    output = environment(tree)["transform"](request["test_input"])
                    if not grid(output):
                        raise ValueError("transform must return a rectangular 2D integer list")
                    return {"status": "done", "passed": passed, "test_output": output}

                def _color_counts(g):
                    counts = {}
                    for r in g:
                        for c in r:
                            counts[c] = counts.get(c, 0) + 1
                    return counts

                def _arc_diag(index, inp, expected):
                    exp_valid = grid(expected)
                    exp_shape = [len(expected), len(expected[0])] if exp_valid else None
                    err = ""
                    actual = None
                    try:
                        actual = environment(tree)["transform"](inp)
                    except BaseException as exc:
                        err = error(exc)[:200]
                        return {
                            "index": index,
                            "exact_match": False,
                            "shape_match": False,
                            "expected_shape": exp_shape,
                            "actual_shape": None,
                            "fg_accuracy": 0.0,
                            "color_diff": {},
                            "error": err,
                        }
                    act_valid = grid(actual)
                    if not act_valid:
                        return {
                            "index": index,
                            "exact_match": False,
                            "shape_match": False,
                            "expected_shape": exp_shape,
                            "actual_shape": None,
                            "fg_accuracy": 0.0,
                            "color_diff": {},
                            "error": "ValueError transform must return a rectangular 2D integer list",
                        }
                    act_shape = [len(actual), len(actual[0])]
                    shape_match = exp_shape == act_shape
                    exact = shape_match and (actual == expected)
                    exp_counts = _color_counts(expected) if exp_valid else {}
                    act_counts = _color_counts(actual)
                    diffs = {}
                    for k in sorted(set(exp_counts) | set(act_counts)):
                        d = act_counts.get(k, 0) - exp_counts.get(k, 0)
                        if d != 0:
                            diffs[str(k)] = d
                            if len(diffs) >= 10:
                                break
                    if not exp_valid or not shape_match:
                        fg_acc = 0.0
                    else:
                        bg = (
                            max(exp_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                            if exp_counts
                            else 0
                        )
                        fg_total = 0
                        fg_ok = 0
                        for r_exp, r_act in zip(expected, actual):
                            for c_exp, c_act in zip(r_exp, r_act):
                                if c_exp != bg or c_act != bg:
                                    fg_total += 1
                                    if c_exp == c_act:
                                        fg_ok += 1
                        if fg_total == 0:
                            fg_acc = 1.0 if exact else 0.0
                        else:
                            fg_acc = round(fg_ok / fg_total, 4)
                    return {
                        "index": index,
                        "exact_match": exact,
                        "shape_match": shape_match,
                        "expected_shape": exp_shape,
                        "actual_shape": act_shape,
                        "actual": actual if not exact else None,
                        "fg_accuracy": fg_acc,
                        "color_diff": diffs,
                        "error": err,
                    }

                train_pairs = request["train_pairs"]
                pairs = [_arc_diag(i, inp, expected) for i, (inp, expected) in enumerate(train_pairs)]
                passed = sum(1 for p in pairs if p["exact_match"])
                total = len(train_pairs)
                if passed < total:
                    return {
                        "status": "failed",
                        "passed": passed,
                        "total": total,
                        "pairs": pairs,
                        "test_output": None,
                    }
                try:
                    output = environment(tree)["transform"](request["test_input"])
                    if not grid(output):
                        raise ValueError("transform must return a rectangular 2D integer list")
                    return {
                        "status": "done",
                        "passed": passed,
                        "total": total,
                        "pairs": pairs,
                        "test_output": output,
                    }
                except BaseException as exc:
                    return {
                        "status": "failed",
                        "passed": passed,
                        "total": total,
                        "pairs": pairs,
                        "test_output": None,
                        "error": error(exc)[:300],
                    }
            # Capture the final expression, result/answer variable, or last printed line.
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = tree.body.pop()
                env = environment(tree)
                value = eval(compile(ast.Expression(last.value), "submission.py", "eval"), env)
            else:
                env = environment(tree)
                value = env.get("result", env.get("answer"))
            if value is None:
                lines = capture.getvalue().strip().splitlines()
                if not lines:
                    raise ValueError("No calculation result")
                value = lines[-1]
            return {
                "status": "done",
                "result": value if type(value) in (int, float, str) else str(value),
            }

    print("READY", flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            result = execute(request)
            payload = json.dumps(result, ensure_ascii=True, allow_nan=False)
            if len(payload) > MAX_RESPONSE:
                raise ValueError("Output too large")
        except BaseException as exc:
            payload = json.dumps({"status": "failed", "error": error(exc)}, ensure_ascii=True)
        finally:
            reset_modules()
        print(payload, flush=True)


class _Worker:
    def __init__(self):
        self.work = tempfile.TemporaryDirectory(prefix="lmfs-sandbox-")
        env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR") if key in os.environ}
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", "-X", "utf8", str(Path(__file__).resolve()), "--worker"],
            cwd=self.work.name,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.responses = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        # A borrowed worker or a replacement can outlive the pool queue.
        # Reap it before TemporaryDirectory finalizers try to remove its cwd.
        atexit.register(self.close)
        try:
            if self.responses.get(timeout=10) != "READY":
                raise RuntimeError("Sandbox worker initialization failed")
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            while line := self.process.stdout.readline(MAX_RESPONSE + 2):
                if len(line) > MAX_RESPONSE + 1 or not line.endswith("\n"):
                    break
                self.responses.put(line.rstrip("\n"))
        finally:
            self.responses.put(None)

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.reader.join(timeout=2)
        try:
            self.process.stdin.close()
        except OSError:
            # A crashed Windows pipe may fail while flushing its final buffer.
            pass
        self.process.stdout.close()
        self.work.cleanup()
        atexit.unregister(self.close)

    def request(self, request, timeout_s):
        if self.process.poll() is not None:
            raise EOFError("Sandbox worker exited")
        self.process.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
        self.process.stdin.flush()
        payload = self.responses.get(timeout=timeout_s)
        if payload is None:
            raise EOFError("Sandbox worker exited")
        return json.loads(payload)


class SandboxPool:
    """A bounded pool of ready subprocesses, replaced on timeout or crash."""

    def __init__(self, max_workers: int = 3):
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self._max_workers = int(max_workers)
        self._workers = queue.Queue()
        self._closed = False
        try:
            for _ in range(max_workers):
                self._workers.put(_Worker())
        except BaseException:
            self.close()
            raise

    def close(self):
        self._closed = True
        while not self._workers.empty():
            self._workers.get_nowait().close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _run(self, request, timeout_s):
        if timeout_s <= 0:
            raise ValueError("timeout must be positive")
        if self._closed:
            raise RuntimeError("SandboxPool is closed")
        worker = self._workers.get()
        start = time.perf_counter()
        replace = False
        try:
            result = worker.request(request, timeout_s)
        except queue.Empty:
            result = {"status": "timeout", "error": "TimeoutError"}
            replace = True
        except (OSError, EOFError, ValueError) as exc:
            result = {"status": "crashed", "error": type(exc).__name__}
            replace = True
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            if replace or self._closed:
                worker.close()
                if not self._closed:
                    self._workers.put(_Worker())
            else:
                self._workers.put(worker)
        result["elapsed_ms"] = elapsed
        return result

    def verify_code(self, code, tests, timeout_s=5.0):
        lines = _test_lines(tests)
        if not lines:
            return {
                "status": "rejected",
                "passed": 0,
                "total": 0,
                "error_type": "NoTests",
                "first_failure": None,
                "elapsed_ms": 0,
            }
        result = self._run({"mode": "code", "code": _source(code), "tests": lines}, timeout_s)
        cases = result.get("cases", [])
        failure = next((row for row in cases if not row["passed"]), None)
        result.update(
            passed=sum(row["passed"] for row in cases), total=len(lines), first_failure=failure
        )
        error = (failure or {}).get("error", result.get("error", ""))
        result["error_type"] = error.split(" ", 1)[0] if error else None
        return result

    def verify_code_matrix(
        self,
        codes: Sequence[str],
        tests: Sequence[dict | str] | str,
        *,
        timeout_s: float = 2.5,
        total_timeout_s: float = 4.0,
    ) -> list[dict]:
        codes_list = list(codes)
        if not codes_list:
            return []
        lines = _test_lines(tests)
        if not lines:
            return [
                {
                    "status": "rejected",
                    "cases": [],
                    "passed": 0,
                    "total": 0,
                    "error_type": "NoTests",
                    "first_failure": None,
                    "elapsed_ms": 0,
                }
                for _ in codes_list
            ]
        start = time.perf_counter()
        deadline = time.monotonic() + max(0.0, float(total_timeout_s))

        def _timeout_entry(elapsed_ms: float) -> dict:
            return {
                "status": "timeout",
                "error": "TimeoutError",
                "cases": [],
                "passed": 0,
                "total": len(lines),
                "first_failure": None,
                "error_type": "TimeoutError",
                "elapsed_ms": elapsed_ms,
            }

        def _eval_one(code: str) -> dict:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return _timeout_entry(0.0)
            return self.verify_code(code, lines, timeout_s=min(float(timeout_s), rem))

        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(len(codes_list), self._max_workers))
        )
        futures = [executor.submit(_eval_one, code) for code in codes_list]
        rem_wait = max(0.0, deadline - time.monotonic())
        done, not_done = concurrent.futures.wait(futures, timeout=rem_wait)
        results: list[dict] = []
        for fut in futures:
            if fut in done:
                try:
                    results.append(fut.result())
                except Exception as exc:
                    results.append(
                        {
                            "status": "crashed",
                            "error": f"{type(exc).__name__} {str(exc)[:200]}",
                            "cases": [],
                            "passed": 0,
                            "total": len(lines),
                            "first_failure": None,
                            "error_type": type(exc).__name__,
                            "elapsed_ms": (time.perf_counter() - start) * 1000,
                        }
                    )
            else:
                results.append(_timeout_entry((time.perf_counter() - start) * 1000))
        if not_done:
            executor.shutdown(wait=False, cancel_futures=True)
        else:
            executor.shutdown(wait=True)
        return results

    def run_arc_program(self, code, train_pairs, test_input, timeout_s=2.0):
        return self._run(
            {"mode": "arc", "code": _source(code), "train_pairs": train_pairs, "test_input": test_input},
            timeout_s,
        )

    def eval_arc_program_detailed(self, code, train_pairs, test_input, timeout_s=2.0):
        return self._run(
            {
                "mode": "arc",
                "code": _source(code),
                "train_pairs": train_pairs,
                "test_input": test_input,
                "detailed": True,
            },
            timeout_s,
        )

    def eval_math_calc(self, code, timeout_s=2.0):
        return self._run({"mode": "calc", "code": _source(code)}, timeout_s)


_default_pool = None
_default_lock = threading.Lock()


def _pool():
    global _default_pool
    with _default_lock:
        if _default_pool is None:
            _default_pool = SandboxPool()
            atexit.register(_default_pool.close)
        return _default_pool


def verify_code(code: str, tests: list[dict] | str, timeout_s: float = 5.0):
    return _pool().verify_code(code, tests, timeout_s)


def verify_code_matrix(
    codes: Sequence[str],
    tests: Sequence[dict | str] | str,
    *,
    timeout_s: float = 2.5,
    total_timeout_s: float = 4.0,
) -> list[dict]:
    return _pool().verify_code_matrix(codes, tests, timeout_s=timeout_s, total_timeout_s=total_timeout_s)


def run_code_tests_sync(code, tests, timeout_s=5.0):
    return verify_code(code, tests, timeout_s)


def run_arc_program(
    code: str, train_pairs: list[tuple], test_input: list[list[int]], timeout_s: float = 2.0
):
    return _pool().run_arc_program(code, train_pairs, test_input, timeout_s)


def eval_arc_program_detailed(
    code: str, train_pairs: list[tuple], test_input: list[list[int]], timeout_s: float = 2.0
):
    return _pool().eval_arc_program_detailed(code, train_pairs, test_input, timeout_s)


def eval_math_calc(code: str, timeout_s: float = 2.0):
    return _pool().eval_math_calc(code, timeout_s)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
