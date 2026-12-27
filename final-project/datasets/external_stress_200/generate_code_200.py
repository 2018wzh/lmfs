"""Compile and strictly verify External Diverse Code-200 benchmark.

Outputs:
  code_200.jsonl       - 200 problems in exact Dev 28 format (no reference solutions leaked).
  code_200_refs.jsonl  - 200 reference Python solutions for self-verification.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import pathlib
import re
import sys

OUT_DIR = pathlib.Path(__file__).resolve().parent
DEV28_PROMPTS_PATH = (
    OUT_DIR.parents[1] / "lmfs-champ" / "reports" / "qwen4_35b_probe" / "dev28_text_prompts.json"
)
RUNTIME_V10_DIR = (
    OUT_DIR.parents[1] / "archives" / "v10" / "pre_clean_w88_backup" / "runtime_v10"
)

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(RUNTIME_V10_DIR))

from code_specs_a import SPECS_A
from code_specs_b import SPECS_B

PROMPT_INSTR = (
    "请用 Python 3 标准库实现下面的函数，保持函数名和参数顺序。"
    "只输出可直接运行的完整源代码（含必要的 import），不要 Markdown、测试或解释。"
)


def main() -> None:
    specs = SPECS_A + SPECS_B
    assert len(specs) == 200, f"Expected 200 specs, got {len(specs)}"

    # Uniqueness check
    names = [s[1] for s in specs]
    assert len(set(names)) == 200, "Duplicate function names found!"

    # Overlap check vs Dev 28
    dev_data = json.loads(DEV28_PROMPTS_PATH.read_text(encoding="utf-8"))
    dev_code = [d for d in dev_data if d.get("kind") == "code"]
    dev_funcs = {
        m.group(1)
        for d in dev_code
        for m in [re.search(r"def\s+([a-zA-Z_]\w*)\s*\(", d["prompt"])]
        if m
    }
    dev_hashes = {
        hashlib.sha256(d["prompt"].strip().encode("utf-8")).hexdigest()
        for d in dev_code
    }
    func_overlap = set(names) & dev_funcs
    assert not func_overlap, f"Function name overlap with Dev 28: {func_overlap}"

    cards = []
    refs = []
    fam_counts = collections.Counter()
    for idx, (family, func_name, statement, sig, ref_code, tests) in enumerate(specs, 1):
        pid = f"code200-{idx:03d}"
        prompt = f"{statement}\n{PROMPT_INSTR}\n{sig}"
        assert hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest() not in dev_hashes
        ast.parse(ref_code)
        test_block = "\n".join(tests)
        ast.parse(test_block)
        cards.append({
            "id": pid,
            "kind": "code",
            "family": family,
            "func_name": func_name,
            "prompt": prompt,
            "reference": test_block,
            "n_tests": len(tests),
        })
        refs.append({
            "id": pid,
            "func_name": func_name,
            "solution": ref_code,
        })
        fam_counts[family] += 1

    # Step 1: fast local exec verification
    exec_failures = []
    for c, r in zip(cards, refs):
        ns: dict = {}
        try:
            exec(r["solution"], ns)
            exec(c["reference"], ns)
        except Exception as e:
            exec_failures.append((c["id"], c["func_name"], repr(e)))
    if exec_failures:
        print("EXEC FAILURES:", exec_failures[:10])
        raise SystemExit(1)
    print(f"Local exec verify: {len(cards)}/{len(cards)} PASSED")

    # Step 2: official runtime_v10 eval_dev.grade + SandboxPool verification
    from eval import eval_dev as ev
    from harness.sandbox import SandboxPool

    pool = SandboxPool(max_workers=2)
    grade_failures = []
    try:
        for c, r in zip(cards, refs):
            status, detail = ev.grade(c, r["solution"], pool)
            if status != "correct":
                grade_failures.append((c["id"], c["func_name"], status, detail))
    finally:
        if hasattr(pool, "close"):
            pool.close()
        elif hasattr(pool, "shutdown"):
            pool.shutdown()

    if grade_failures:
        print("GRADE FAILURES:", len(grade_failures), grade_failures[:15])
        raise SystemExit(1)
    print(f"Official runtime_v10 ev.grade verify: {len(cards)}/{len(cards)} PASSED")

    out_path = OUT_DIR / "code_200.jsonl"
    ref_path = OUT_DIR / "code_200_refs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for c in cards:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with ref_path.open("w", encoding="utf-8") as f:
        for r in refs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"OK: wrote {len(cards)} problems to {out_path}")
    print(f"OK: wrote {len(refs)} solutions to {ref_path}")
    print(f"Families ({len(fam_counts)}): {dict(fam_counts)}")
    print(f"Dev28 Code func-name overlap: 0, exact-prompt overlap: 0")


if __name__ == "__main__":
    main()
