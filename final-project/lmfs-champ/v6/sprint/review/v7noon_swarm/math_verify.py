"""Read-only consistency check. No original item, student response or key required."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "final7"
TAGS = ("z7ymbpick_a", "z7ymbpick_b")
PIN = ("6cb6a512112f79478199dabb51928b72071b8f31f12ac805b5e0f16c4d21ed5d",
       "a1cd95c0e9d31928ef5df8a506a7bd4085089189aed016dcbe3939390a63ac41")


def check():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    findings = json.loads((HERE / "math.json").read_bytes())
    confirmed = {k:v for k,v in json.loads((HERE/"verified.json").read_bytes()).items() if v["k"] == "math"}
    meta = json.loads((SOURCE/"atlas3.json").read_bytes())
    path = SOURCE / "atlas3.jsonl.gz"
    assert sha256(path.read_bytes()).hexdigest() == meta["sha"]
    assert len(findings) == 56 and set(findings) == set(confirmed)
    assert all(re.fullmatch(r"[0-9a-f]{12}", k) and set(v) == {"cause","a","b","diagnosis","next"}
               and all(isinstance(t,str) and t.strip() for t in v.values()) and v["a"] != v["b"]
               for k,v in findings.items())
    per_run = {t:{} for t in TAGS}
    with gzip.open(path,"rt",encoding="utf8") as inp:
        for line in inp:
            if not any(tag in line for tag in TAGS):
                continue
            row = json.loads(line)
            if row["run"] in TAGS and row["kind"] == "math":
                reg = per_run[row["run"]]
                assert row["id"] not in reg and row["observed"] and row["dropped"] == 0
                reg[row["id"]] = row
    totals = []
    for key, tag, seed, pin in zip(("a","b"), TAGS, (6101,6102), PIN):
        m = meta["runs"][tag]
        assert (m["seed"], m["source_sha256"]) == (seed,pin)
        assert set(per_run[tag]) == set(findings)
        summary = Counter()
        for uid, row in per_run[tag].items():
            status = confirmed[uid][key]
            slots = {c["slot"]:c for c in row["calls"] if c.get("slot") is not None}
            hit = row["final"] == "correct"
            first = row["fast"] == "correct"
            assert not (hit and status["reserve"])
            assert all(slots[int(s.removeprefix("CALC"))].get("cluster") is not None
                       for s in status.get("matched_slots",[]))
            if not hit:
                assert ("calc" in status["reserve"]) == bool(status.get("matched_slots"))
                assert ("native" in status["reserve"]) == bool(status.get("native_match"))
            segments = [e for e in row["events"] if e["event"] == "native_segment"]
            assert len(segments) <= 1
            closed = bool(segments and segments[0]["state"] == "closed")
            assert closed == ("native_match" in status)
            summary.update(first=int(first), hit=int(hit), gained=int(hit and not first),
                           lost=int(first and not hit), native=len(segments), closed=int(closed),
                           native_match=int(status.get("native_match",False)),
                           early=int(row["steps"]["reason"] == "two_scripts_and_fast"),
                           reserved_calc=int("calc" in status["reserve"]),
                           reserved_native=int("native" in status["reserve"]),
                           reserved_union=int(bool(status["reserve"])),
                           slots=len(slots), valid=sum(c.get("check")=="valid" for c in slots.values()),
                           duplicate=sum(c.get("check")=="duplicate" for c in slots.values()),
                           capped=sum(c.get("finish")=="length" for c in slots.values()))
        print(tag, dict(summary))
        totals.append(summary["hit"])
    release = json.loads((SOURCE/"v7finalnoon_result.json").read_bytes())["dev"]
    assert sum(totals)/len(totals) == release["subject_avg"]["math"]
    print("paired", dict(Counter(tuple(per_run[t][k]["final"] for t in TAGS) for k in findings)))


if __name__ == "__main__":
    check()
