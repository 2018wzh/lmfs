"""Read-only audit of de-identified CAST decision telemetry. No solver or model imports."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
TAGS = ("mb_tuning2", "mb_tuning", "shared_retest", "mb_shared_4")
SOURCE_SHA256 = "871f48e0848b8cf6048c2dafc5b7de820cc25f45f341bbca65a831b69bd979c2"


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def decisions(probabilities, leaders, margin, confidence):
    """Inputs are ordered by the deployed mean. No IDs, labels or grades are inputs."""
    choices = range(9)
    assert len(probabilities) == len(leaders) == 3
    assert all(len(p) == 9 and all(math.isfinite(v) and v >= 0 for v in p)
               and abs(sum(p) - 1) < 1e-4 for p in probabilities)
    means = [sum(p[i] for p in probabilities) / 3 for i in choices]
    assert all(a >= b - 1e-5 for a, b in zip(means, means[1:]))
    assert abs(means[0] - confidence) < 2e-5 and abs(means[0] - means[1] - margin) < 2e-5
    assert all(i in choices and p[i] >= max(p) - 1e-5 for p, i in zip(probabilities, leaders))
    disagreement = len(set(leaders)) > 1
    gates = {
        "all": True,
        "disagreement": disagreement,
        "margin_lt_015": margin < 0.15,
        "unanimous_margin_lt_015": not disagreement and margin < 0.15,
        "confidence_lt_060": confidence < 0.60,
    }
    pools = {"top2": {0, 1}, "top2_union_leaders": {0, 1, *leaders}, "top3": {0, 1, 2}}
    vote, votes = Counter(leaders).most_common(1)[0]

    def strict_best(vals):
        winner = max(vals)
        return vals.index(winner) if vals.count(winner) == 1 else 0

    # Strict majority, mean log probability, and sum of within-order midranks.
    # Ties retain the deployed selection. Do not infer a ranking from zero mass.
    log_scores = [sum(math.log(p[i]) if p[i] else -math.inf for p in probabilities) for i in choices]
    rank_scores = [sum((v < p[i]) - (v > p[i]) for p in probabilities for v in p) for i in choices]
    picks = {
        "strict_majority": vote if votes >= 2 else 0,
        "geometric_mean": strict_best(log_scores),
        "rank_sum": strict_best(rank_scores),
    }
    return gates, pools, picks


def aggregate(observations):
    """Select first, then use only the anonymous reference rank to grade the frozen choices."""
    coverage = defaultdict(Counter)
    changes = defaultdict(Counter)
    for probs, leaders, margin, confidence, reference_rank in observations:
        gates, pools, picks = decisions(probs, leaders, margin, confidence)
        assert 1 <= reference_rank <= 9
        y = reference_rank - 1
        for gate, active in gates.items():
            if not active:
                continue
            counts = coverage[gate]
            counts["covered"] += 1
            counts["at_risk"] += int(y == 0)
            counts["missed"] += int(y != 0)
            for name, pool in pools.items():
                counts[name] += int(y != 0 and y in pool)
        for rule, pick in picks.items():
            result = changes[rule]
            result["changed"] += int(pick != 0)
            result["rescued"] += int(y != 0 and pick == y)
            result["lost"] += int(y == 0 and pick != 0)
            result["wrong_to_wrong"] += int(pick != 0 and y != 0 and pick != y)
            result["hits"] += int(pick == y)
    for r in changes.values():
        assert r["changed"] == r["rescued"] + r["lost"] + r["wrong_to_wrong"]
        assert r["hits"] == coverage["all"]["at_risk"] + r["rescued"] - r["lost"]
    return dict(coverage=coverage, zero_call_changes=changes)


def practice(frozen):
    """Check whether the archived live encounters contain the frozen two-tile misses."""
    result = {}
    for tag, match in read(REVIEW / "practice.json").items():
        stats = Counter()
        for key, card in match["cards"].items():
            if card["kind"] != "cast":
                continue
            stats["cards"] += 1
            stats["fixed_two_tile_misses"] += int(frozen[key]["final"] != "correct")
            turns = {act["turn"]: agent for agent in card["agents"].values()
                     for act in agent["actions"] if act["action"] == "answer"}
            assert len(turns) == card["counts"]["answer"] and 1 in turns
            assert card["counts"].get("correct", 0) == 1
            helped = "helped" if turns[1]["help"] else "no_help"
            stats[helped] += 1
            stats[helped + "_first_hit"] += int(len(turns) == 1)
        result[tag] = stats
    return result


def check(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("expected the frozen, de-identified 56-row diagnostic")
    data = json.loads(raw)
    prior = {k: v["runs"] for k, v in read(REVIEW / "dev.json")["questions"].items()
             if v["kind"] == "cast"}
    assert data.keys() == prior.keys() and len(data) == 56
    observations = []
    trigger_ids = defaultdict(list)
    change_ids = defaultdict(list)
    bank_net = defaultdict(Counter)
    by_tile = defaultdict(Counter)
    tied = Counter()
    for key, versions in sorted(data.items()):
        assert set(versions) == set(TAGS)
        r = versions[TAGS[0]]
        # Four identical probability traces are one observation. The label rank
        # stays local to scoring. No rank, answer, probability or mask is printed.
        assert all(versions[t] == r for t in TAGS)
        assert r["extra"] == 0 and len(r["tiles"]) == 2 and 5 in r["tiles"]
        p, votes, mean = r["probs"], r["top"], r["means"]
        assert all(abs(sum(v[i] for v in p) / 3 - mean[i]) < 1e-10 for i in range(9))
        gap, confidence = mean[0] - mean[1], mean[0]
        gates, _, picks = decisions(p, votes, gap, confidence)
        top_tie = any(row.count(max(row)) > 1 for row in p)
        tied["within_any_order"] += int(top_tie)
        tied["mean"] += int(mean[0] == mean[1])
        for gate, triggered in gates.items():
            if triggered and gate != "all":
                trigger_ids[gate].append(key)
        for name, pick in picks.items():
            if pick:
                change_ids[name].append(key)
                tied[name + "_changed_with_tie"] += int(top_tie)
        # Diagnostic labels below cannot affect the gates or policy outputs.
        y = r["label_rank"]
        for t in TAGS:
            logged = prior[key][t]
            assert (logged["final"] == "correct") == (y == 1)
            assert logged["eq_final"] == 0 and logged["valid_orders"] == 3
            assert round(confidence, 5) == logged["confidence"] and round(gap, 5) == logged["margin"]
            assert gates["disagreement"] == logged["disagreement"]
            assert logged["n"] == (6 if t in TAGS[:2] and gates["disagreement"] else 3)
        observations.append((p, votes, gap, confidence, y))
        group = "center_corner" if set(r["tiles"]) & {1, 3, 7, 9} else "center_edge"
        by_tile[group].update(total=1, hit=int(y == 1), disagreement=int(gates["disagreement"]))
        for rule, pick in picks.items():
            bank_net[rule][key.rsplit("-", 1)[0]] += int(pick == y - 1) - int(y == 1)
    report = aggregate(observations)
    assert all(len(net) == 28 for net in bank_net.values())
    leave_one = {}
    for name, net in bank_net.items():
        residual = [sum(net.values()) - d for d in net.values()]
        leave_one[name] = {"min_net": min(residual), "max_net": max(residual)}
    timings = []
    for a, b in zip(TAGS[:2], TAGS[2:]):
        deltas = [prior[k][a]["ms"] - prior[k][b]["ms"] for k in trigger_ids["disagreement"]]
        timings.append(dict(extra=a, base=b, count=len(deltas), median_ms=statistics.median(deltas),
                            sum_question_ms=sum(deltas)))
    report.update(scope="56 repeated Dev inputs, four aligned runs", ties=tied, trigger_ids=trigger_ids,
                  changed_ids=change_ids, leave_one_bank_out=leave_one, tile_groups=by_tile,
                  extra_ms=timings, practice=practice({k: v[TAGS[0]] for k, v in prior.items()}))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="local de-identified cast.json. Never bundle with runtime.")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("verification requires standard Python mode, without -O")
    print(json.dumps(check(args.input), indent=2, sort_keys=True))
