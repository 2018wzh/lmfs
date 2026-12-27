"""Verify the isolated picture export and print only aggregate counts.

Usage: python -B picture_check.py path/to/isolated/picture.json
No questions, images or generated text are written to disk or stdout.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


def task(prompt):
    if "歇后语" in prompt:
        return "continuation"
    if any(x in prompt for x in ("姓名", "人名", "名字")):
        return "person"
    if "城市" in prompt or "地名" in prompt:
        return "place"
    if "四字词语" in prompt:
        return "phrase"
    assert "成语" in prompt
    return "idiom4" if explicit_length(prompt) == 4 else "idiom"


def explicit_length(prompt):
    # Descriptive categories in this fixed audit, not an inference policy.
    match = re.search(r"([四三两二])(?:个汉?)?字", prompt)
    return {"四": 4, "三": 3, "两": 2, "二": 2}[match[1]] if match else None


def main(path):
    if not __debug__:
        raise RuntimeError("Assertions required")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != "4417a6a45c21c2b863ec7bdc8aff1d0e31112330ecb8725ec8578afdf7468cf7":
        raise ValueError("Expected the isolated picture export")
    data = json.loads(raw)
    folder = Path(__file__).resolve().parent
    audit = json.loads((folder.parent / "dev.json").read_bytes())["questions"]
    audit = {k: v["runs"] for k, v in audit.items() if v["kind"] == "picture"}
    assert data.keys() == audit.keys() and len(data) == 56
    tags = {"mb_tuning", "mb_tuning2", "shared_retest", "mb_shared_4"}
    types, stats, seen = {}, Counter(), set()
    for key, entry in data.items():
        assert set(entry["runs"]) == set(audit[key]) == tags
        primary = entry["runs"]["mb_tuning2"]
        for tag, current in entry["runs"].items():
            old = audit[key][tag]
            assert current["requests"] == primary["requests"]
            assert current["verify"] == primary["verify"]
            first, alt = current["requests"]
            assert all(r["finish_reason"] == "stop" and re.fullmatch(r"[\u3400-\u9fff]+", r["text"])
                       for r in (first, alt))
            decision = current["verify"]["verify_decision"]
            assert decision == old["verify_decision"]
            assert (first["text"] == alt["text"]) == (decision == "same")
            assert current["fast"] == first["text"]
            assert current["final"] == (alt if decision == "replace" else first)["text"]
            assert current["fast_grade"] == old["fast"] and current["final_grade"] == old["final"]
            gaps = [round(a["margin"], 5) for a in current["verify"]["attempts"]]
            assert gaps == old["swaps"] and len(gaps) == (0 if decision == "same" else 2)
        prompt = entry["prompt"]
        group = types.setdefault(task(prompt), Counter())
        group[primary["final_grade"]] += 1
        group["same_review"] += int(decision == "same" and primary["final_grade"] == "review")
        length = explicit_length(prompt)
        stats["explicit"] += int(length is not None)
        for stage in ("fast", "final"):
            stats["bad_" + stage] += int(length is not None and length != len(primary[stage]))
        stats[decision] += 1
        stats["prompt_echo"] += int(primary["final"] in prompt)
        if primary["final_grade"] == "review":
            seen.add(key)
    assert len(seen) == 22 and stats == dict(explicit=49, bad_fast=2, bad_final=3,
                                             same=49, keep=6, replace=1, prompt_echo=2)
    report = (folder / "picture.md").read_text(encoding="utf8")
    listed = re.findall(r"^\| `(bank-\d\d-\d\d)` \| (?:同答|保留|替换) \|", report, flags=re.M)
    assert len(listed) == 22 and set(listed) == seen
    print(json.dumps(dict(questions=len(data), runs=len(tags), counts=stats, groups=types)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
