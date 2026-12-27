"""Offline V8 planning audit. Use sanitized V7 evidence only. No model or network.
Run without flags to verify the tables. --hours is a fresh-start planning scenario.
"""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import math
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVIDENCE = ROOT / "lmfs-champ/v6/sprint/review/v7noon_swarm"
PLAN = (ROOT / "V8_PLAN.md").read_text(encoding="utf-8-sig")
KINDS = {"poem": "诗经", "math": "数学", "arc": "ARC", "cast": "角色",
         "code": "代码", "picture": "看图", "riddle": "谜语"}
WEIGHT = {k: 15 if k in ("code", "cast") else 10 for k in KINDS}
GPU0 = {"arc", "picture", "riddle"}
PINS = {
    "observations.json": "3dc3ae535adc621a8212187c967f6b863dc93cb35d111bef65b4f2d0a4c88708",
    "signals.json": "527fb84e444f612a548b9ab774b601ea631b3181bbae929dc10cc314f927e179",
    "counterfactual.json": "b4181d35e5f8bb98a95752a65a0fa70833bb867e9c9e248dfbcbb563a2d2b10b",
}

def frozen(name):
    raw = (EVIDENCE / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PINS[name], name
    return json.loads(raw)

def table(header):
    part = PLAN[PLAN.index("| " + header + " |"):]
    lines = []
    for line in part.splitlines():
        if not line.startswith("|"):
            break
        lines.append([s.strip().strip("*").replace(",", "") for s in line.strip("|").split("|")])
    assert all(len(r) == len(lines[0]) for r in lines)
    return lines[0], lines[2:]

def weighted(counts):
    return sum(counts[k] * w for k, w in WEIGHT.items())

def coverage():
    records = frozen("observations.json")
    assert len(records) == 448 and sum(c["k"] == "object" for c in records.values()) == 56
    columns = [dict() for _ in range(4)]
    per_kind = {}
    spare_points = [0, 0]
    native = Counter()
    stable_mb = stable_v7 = 0
    for k in KINDS:
        subset = [c for c in records.values() if c["k"] == k]
        assert len(subset) == 56
        hits = [sum(c[s]["final"] == "correct" for c in subset) for s in "ab"]
        extra = [sum(bool(c[s]["proof"]["reserve"]) for c in subset) for s in "ab"]
        for j in range(2):
            spare_points[j] += extra[j] * WEIGHT[k]
        groups = Counter()
        for c in subset:
            was_stable = all(c["history"]["mb"])
            is_stable = all(c["history"]["main"])
            assert not was_stable or is_stable
            stable_mb += was_stable
            stable_v7 += is_stable
            if k in ("math", "picture") and was_stable and any(
                    c[s]["proof"].get("native_match") is False for s in "ab"):
                native[k + "_stable_lost"] += 1
            spare = [bool(c[s]["proof"]["reserve"]) for s in "ab"]
            past = bool(c["history"]["count"])
            groups["past"] += past
            groups["union"] += past or any(spare)
            groups["any_spare"] += any(spare)
            groups["both_spare"] += all(spare)
            if c["state"] in ("miss", "review"):
                bucket = "spare" if any(spare) else "past_only" if past else "no_hit"
                groups[bucket] += 1
                if bucket == "no_hit" and c["state"] == "review":
                    groups["unresolved_review"] += 1
            for s in "ab":
                r = c[s]
                ok = r["final"] == "correct"
                assert not (ok and r["proof"]["reserve"])
                if r["native"]:
                    native["attempts"] += 1
                    if "native_match" in r["proof"]:
                        hit = r["proof"]["native_match"]
                        native["closed"] += 1
                        native[k + "_wins"] += hit and not ok
                        native[k + "_losses"] += ok and not hit
        columns[0][k] = sum(hits) / 2
        columns[1][k] = (sum(hits) + sum(extra)) / 2
        columns[2][k] = groups["past"]
        columns[3][k] = groups["union"]
        per_kind[k] = dict(groups, hits=hits, extra=extra)
    assert spare_points == [210, 220]
    assert (stable_mb, stable_v7) == (244, 251)
    assert native["math_stable_lost"] == 1 and native["picture_stable_lost"] == 3
    sums = {key: sum(v.get(key, 0) for v in per_kind.values()) for key in (
        "any_spare", "both_spare", "spare", "past_only", "no_hit", "unresolved_review")}
    assert list(sums.values()) == [22, 17, 20, 11, 106, 43]
    assert per_kind["arc"]["no_hit"] == 25 and per_kind["cast"]["no_hit"] == 21
    retry = frozen("counterfactual.json")
    signals = [x for v in frozen("signals.json").values() for x in v.values()]
    rejected = [x for x in signals if "rejected_suffix_match" in x]
    assert len(signals) == native["attempts"] == 180 and native["closed"] == 44
    assert len(rejected) == 9 and sum(x["rejected_suffix_match"] for x in rejected) == 6
    assert sum(x["restart"] > 0 for x in signals) == 68 and sum(x["end"] == "length" for x in signals) == 112
    assert retry["signals"]["parsed_out_wins"] == 0 and retry["signals"]["parsed_out_losses"] == 2
    for k in ("picture", "math"):
        for what in ("wins", "losses"):
            assert native[k + "_" + what] == retry[k][what]
    names, lines = table("学科 | V7 实得均值")
    assert len(lines) == 8 and len(names) == 10
    body = {r[0]: list(map(float, r[1:])) for r in lines}
    results = {}
    for j, label in enumerate(names[1:]):
        col = {k: body[cn][j] for k, cn in KINDS.items()}
        assert all(0 <= x <= 56 for x in col.values())
        raw = weighted(col)
        assert round(raw / 28, 2) == body["七科加权分"][j], label
        row = dict(raw=raw, score=round(raw / 28, 6), subjects=col)
        if j < 4:
            assert col == columns[j], label
        else:
            gap = {k: max(0, int(col[k]) - columns[3][k]) for k in KINDS}
            row.update(outside_union=gap, min_outside_count=sum(gap.values()),
                       min_outside_raw=weighted(gap), raw_gain_needed=raw-weighted(columns[0]))
        results[label] = row
    assert results["115 原案"]["min_outside_count"] == 5
    assert results["115 数学优先"]["min_outside_count"] == 3
    return dict(scope="冻结 Dev 28 事后覆盖与目标组合。仅用于规划，无线上择优、无模型调用。",
                pins=PINS, subjects=per_kind, totals=sums, spare_raw=spare_points,
                needed_share_to_110=round(310 / sum(spare_points), 6),
                native=native, stable=dict(mb=stable_mb, v7=stable_v7), columns=results)

def training():
    _, rows = table("学科 | 子专家与任务")
    main = {r[0]: list(map(int, r[2:])) for r in rows[:-1]}
    assert [sum(v[j] for v in main.values()) for j in range(4)] == [10200, 2550, 2040, 352]
    assert sum(len(re.findall(r"\b[A-Z][0-9]+\b", r[1])) for r in rows[:-1]) == 34
    _, pilot = table("学科 | 诊断题")
    assert len(pilot) == 7 and sum(int(r[1]) for r in pilot) == 144
    header, tokens = table("项目 | 数学 | ARC | 看图")
    costs = [0, 0]
    actions = 0
    for k, cn in KINDS.items():
        n, short, online, rank = main[cn]
        i, y, d = (int(r[header.index(cn)]) for r in tokens)
        assert short * 4 == online * 5 == n
        costs[int(k not in GPU0)] += (n + online) * (i + y) + short * (i + d)
        actions += online * y
    assert costs == [10210880, 10615680] and actions == 1607680
    return dict(sft_per_card=costs, online_actions=actions, diagnostic_items=144)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Save aggregate evidence as coverage.json")
    parser.add_argument("--hours", type=float, help="Hours to the first integrated candidate, from a fresh start")
    parser.add_argument("--sft", type=float, default=500, help="Unadjusted tokens/s per training GPU")
    parser.add_argument("--online", type=float, default=50, help="System-wide consumed actions/s")
    parser.add_argument("--other", type=float, default=4.75, help="Wall hours for all other critical path work")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for the audit")
    info = coverage()
    info["training"] = training()
    path = HERE / "coverage.json"
    if args.write:
        path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    assert json.loads(path.read_bytes()) == info
    print("Verified 392 paired cases, 9 score columns, 144 diagnosis items, 34 experts and the training budget.")
    if args.hours is not None:
        values = [args.hours, args.sft, args.online]
        if not all(math.isfinite(x) and x > 0 for x in values) or not math.isfinite(args.other) or args.other < 0:
            parser.error("Use finite positive hours and throughputs, and nonnegative other time.")
        sft = max(info["training"]["sft_per_card"]) / (args.sft * .85 * 3600)
        online = info["training"]["online_actions"] / (args.online * 3600)
        seconds = (args.hours - args.other - sft) * 3600
        required = info["training"]["online_actions"] / seconds if seconds > 0 else math.inf
        print(f"10200 planning scenario only. SFT {sft:.2f} h, online {online:.2f} h, other {args.other:.2f} h, "
              f"slack {(args.hours - sft - online - args.other)*60:+.1f} min, required {required:.2f} actions/s.")
if __name__ == "__main__":
    main()
