"""Read-only check of the anonymized code report against the frozen final7 aggregates."""
from collections import Counter
import gzip
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent.parent / "final7"


def check():
    records = json.loads((HERE / "code.json").read_bytes())
    runs = json.loads((FINAL / "roundnoon_runs.json").read_bytes())["runs"]
    selected = {"z7ymbpick_a": {}, "z7ymbpick_b": {}}
    with gzip.open(FINAL / "atlas3.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] != "code" or row["run"] not in selected:
                continue
            group = selected[row["run"]]
            assert row["id"] not in group
            group[row["id"]] = row
    assert __debug__ and len(records) == 56
    output = {}
    for tag, cases in selected.items():
        side = tag[-1]
        assert cases.keys() == records.keys()
        assert runs[tag]["seed"] == (6101 if side == "a" else 6102)
        totals = Counter()
        for uid, row in cases.items():
            assert re.fullmatch(r"[a-f0-9]{12}", uid)
            note = records[uid]
            assert set(note) == {"a", "b", "cause", "diagnosis", "next"} and all(note.values())
            desc = note[side]
            evidence = row["evidence"]
            assert desc.startswith("首答" + ("对" if row["fast"] == "correct" else "错") + "，")
            assert str(evidence["valid_candidates"]) + "份有效程序" in desc
            assert ("换解后" in desc) == row["changed"]
            if row["changed"]:
                assert row["last"].split("_")[-1] + "过" in desc
                assert ("救回" in desc) == (row["fast"] != row["final"])
            assert ("耗尽预算" in desc) == (evidence["replace_reason"] == "budget_exhausted")
            totals.update(n=1, calls=row["calls_total"], changed=int(row["changed"]),
                          correct=int(row["final"] == "correct"), fast=int(row["fast"] == "correct"),
                          gain=int(row["fast"] != "correct" and row["final"] == "correct"),
                          regression=int(row["fast"] == "correct" and row["final"] != "correct"),
                          tokens=row["tokens_total"], truncated=row["cut_total"])
        official = runs[tag]["subjects"]["code"]
        assert all(official[key] == val for key, val in totals.items())
        assert abs(sorted(row["final_ms"] for row in cases.values())[53] - official["p95_ms"]) < .01
        output[side] = dict(totals)
    assert json.loads((FINAL / "v7finalnoon_result.json").read_bytes())["dev"]["subject_avg"]["code"] == (
        output["a"]["correct"] + output["b"]["correct"]) / 2
    left, right = selected.values()
    output["paired"] = Counter(left[k]["final"] + "/" + right[k]["final"] for k in left)
    return output


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
