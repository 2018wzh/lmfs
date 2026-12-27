"""Offline evidence counts. Optional --visible accepts the authorized Dev-only export."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

REVIEW = Path(__file__).resolve().parents[1]
SPRINT = REVIEW.parent


def read(path):
    return json.loads(path.read_bytes())


def behavior(row):
    assert row["valid"] and not row["scoring_error"] and not row["leakage_errors"]
    events = [(e["turn"], e["actor"], e["action"], e["verdict"]) for e in row["transcript"]]
    assert all(a == "answer" for _, who, a, _ in events if who == "opponent")
    assert row["net_score"] == row["self_score"] - row["opp_score"]
    first = row["first_guess_turn"]
    first_hit = bool(first and first == row["turns"] and row["outcome"] == "win")
    # At the first eligible turn in this proxy, at least two yes replies
    # would trigger a guess even with the early branch disabled.
    only_early = False
    if row["triggered"]:
        assert row["arm"] == 1 and first == (5 if row["seat"] == "first" else 6)
        only_early = sum(v == "yes" for t, _, _, v in events if t < first) < 2
    return dict(
        seat=row["seat"], outcome=row["outcome"], own=row["self_score"],
        opp=row["opp_score"], net=row["net_score"], no_guess=first is None,
        first_hit=first_hit, triggered=row["triggered"], early_unique=only_early,
        early_hit=only_early and first_hit, guesses=row["student_guess_count"],
        asks=row["student_ask_count"], opp_after_ask=row["opp_win_immediately_after_our_ask"],
        opp_moves=sum(who == "opponent" for _, who, _, _ in events),
    )


def object_pairs():
    source = SPRINT / "paired_object" / "games.jsonl"
    expected = read(SPRINT / "object_summary.json")
    assert sha256(source.read_bytes()).hexdigest() == expected["games_sha256"]
    rows = {}
    with source.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            key = row["i"], row["arm"]
            assert key not in rows
            rows[key] = behavior(row)
    assert len(rows) == 192
    pairs = [(rows[i, 0], rows[i, 1]) for i in range(96)]
    assert all(a["seat"] == b["seat"] for a, b in pairs)
    summary = {}
    for seat in ("first", "second", "both"):
        group = [(a, b) for a, b in pairs if seat == "both" or a["seat"] == seat]
        out = dict(n=len(group))
        for arm, name in enumerate(("base", "early")):
            sample = [p[arm] for p in group]
            out[name] = {k: sum(x[k] for x in sample) for k in sample[0] if k not in ("seat", "outcome")}
            out[name]["outcomes"] = Counter(x["outcome"] for x in sample)
        out["transitions"] = Counter(a["outcome"] + "->" + b["outcome"] for a, b in group)
        out["net_deltas"] = Counter(b["net"] - a["net"] for a, b in group)
        summary[seat] = out
    both = summary["both"]
    assert (both["early"]["net"] - both["base"]["net"]) / 96 == expected["mean_paired_net"]
    return summary


def practice():
    result = {}
    for tag, evidence in read(REVIEW / "practice.json").items():
        counts = Counter()
        for card in evidence["cards"].values():
            if card["kind"] not in ("object", "riddle"):
                continue
            agents = card["agents"]
            if card["kind"] == "riddle":
                counts["riddle_help"] += sum(a["help"] for a in agents.values())
                counts["riddle_hints"] += sum(bool(a["hint_phases"]) for a in agents.values())
                if card["counts"]["answer"] == 2:
                    counts["riddle_second"] += 1
                    counts["riddle_second_proxy_hit"] += card["counts"].get("correct", 0)
                continue
            counts["object_cards"] += 1
            history = {team: [] for team in agents}
            for t, team, act in sorted((act["turn"], team, act["action"])
                                       for team, agent in agents.items() for act in agent["actions"]):
                other = history["B" if team == "A" else "A"]
                if t >= 5 and "answer" not in history[team] and other[-2:] == ["answer", "answer"]:
                    counts["early_eligible"] += 1
                history[team].append(act)
                if act == "answer":
                    counts[f"guess_turn_{t}"] += 1
            for k in ("ask", "no", "answer", "wrong"):
                counts["object_" + k] += card["counts"].get(k, 0)
        counts.setdefault("early_eligible", 0)
        result[tag] = counts
    return result


def riddle(visible_path=None):
    questions = {q: d["runs"] for q, d in read(REVIEW / "dev.json")["questions"].items()
                 if d["kind"] == "riddle"}
    assert len(questions) == 56
    report = Path(__file__).with_name("riddle.md").read_text(encoding="utf-8")
    labels = re.findall(r"^\| (bank-\d+-\d+) \| (同答|不同) \|", report, flags=re.M)
    pending = {q for q, v in questions.items() if v["mb_tuning"]["final"] == "review"}
    assert len(labels) == 28 and {q for q, _ in labels} == pending
    assert all(questions[q]["mb_tuning"]["conflict"] == (group == "不同") for q, group in labels)
    visible = read(visible_path) if visible_path else {}
    if visible_path:
        assert visible.keys() == questions.keys()
    counts = Counter()
    for q, runs in questions.items():
        a, b = runs["mb_tuning"], runs["mb_tuning2"]
        assert a["eq_final"] == b["eq_final"] and a["changed"] == b["changed"]
        counts["changed"] += a["changed"]
        counts["stable_review"] += all(d["final"] == "review" for d in runs.values())
        if a["final"] == "review":
            counts["review_compared" if a["conflict"] else "review_single"] += 1
        if visible_path:
            results = visible[q]["runs"]
            assert results.keys() == runs.keys()
            assert all(r["final_grade"] == runs[tag]["final"] for tag, r in results.items())
            generations = [[r["text"] for r in results[t]["requests"]
                            if r["stage"] in ("fast", "repair")] for t in ("mb_tuning", "mb_tuning2")]
            assert len(generations[0]) == 2 and generations[0] == generations[1]
            first, second = generations[0]
            assert (first != second) == a["conflict"]
            counts["identical_generations"] += first == second
            if q == "bank-27-07":
                full = results["mb_shared_4"]["final"]
                short = results["mb_tuning"]["final"]
                assert full.startswith(short) and full != short
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--visible", type=Path, help="Optional approved riddle.json Dev export")
    args = cli.parse_args()
    print(json.dumps(dict(proxy=object_pairs(), practice=practice(), riddle=riddle(args.visible)), indent=2))
