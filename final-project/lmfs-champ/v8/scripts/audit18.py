from factory18 import D, rows, dump, sha, audit, sb, pp
import re, json, sys
from collections import Counter

out = []
for p in sorted(D.glob("*_v2.jsonl")):
    b = audit(p)
    checks = 0
    for x in rows(p):
        k = x["kind"]
        t = x["target"]
        m = x["meta"]
        q = x["prompt"]
        if k == "arc":
            grids = [
                [[int(c) for c in line] for line in block.strip().splitlines()]
                for block in re.findall(r"(?:^\d+\n?)+", q, re.M)
            ]
            assert len(grids) == 2 * m["train"] + 1
            r = sb.run_arc_program(t, list(zip(grids[:-1:2], grids[1::2])), grids[-1])
            assert r["passed"] == m["train"] and r["test_output"] == m["test_output"]
            checks += 1 + m["train"]
        if k == "math":
            assert str(sb.eval_math_calc(t)["result"]) == x["final"]
            checks += 1
        if k == "code":
            r = sb.verify_code(t, m["tests"])
            assert r["passed"] == r["total"] == 6 and all(
                not c["stdout"] for c in r["cases"]
            )
            checks += 6
        if k == "poem":
            assert pp.extract_poem_skeleton(q).missing_count == len(t)
            checks += 1
    b["verified_cases"] = checks
    out.append(b)
report = dict(
    files=out,
    bank52_leakage_hits=sum(b["bank52_leakage_hits"] for b in out),
    bank52_sha256="001f64aa124ab63c575468adab94e92368c56f61ee6e36f6074cb16482b116fa",
    checks="w4gate.safe + audit_v4_harvest.check_file_leakage + V8 sandbox replay. Poem checks are reconstruction, not execution. Public edition training whitelist, reject normalized 3-grams and complete segments >=2 from 31 nontraining works. No bank52 verse fingerprints; independent blind coverage unproven.",
)
assert len(out) == 4
(D / "manifest.json").write_bytes(json.dumps(report, indent=2).encode())
(D / "SHA256SUMS").write_bytes(
    "".join(
        f"{sha(p.read_bytes())}  {p.name}\n"
        for p in sorted([D / "manifest.json", *D.glob("*_v2.jsonl")])
    ).encode()
)
print([(x["file"], x["rows"], x["verified_cases"]) for x in out])
