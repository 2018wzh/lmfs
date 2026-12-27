"""Static audit of a pinned Dev-only export. Emit counts and anonymous IDs only."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

TAGS = ("shared_retest", "mb_shared_4", "mb_tuning2", "mb_tuning")
EXPORT = "ed45d4d7558fff2c6c15b9c4ebeb4d31cdfbccd0d5980d98d0a52a3048c96f94"


def han(s):
    return "".join(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002a6df]", s))


def mask(prompt):
    lines = [s.strip() for s in prompt.splitlines() if s.strip() not in ("", "[POEM]", "答案：")]
    body = [s for s in lines if not s.startswith("《诗经》") and "请按原序" not in s and "只输出诗文" not in s]
    return "".join("_" if c in "_＿" else c for c in "".join(body or lines) if c in "_＿" or han(c))


def cleaned(text):
    s = text.rsplit("</think>", 1)[-1].strip()
    return "" if "<think>" in s else re.sub(r"^答案[：:]\s*", "", s).strip()


def name(text):
    s = text.split("\n")[0].strip(" 《》")
    parts = s.split("·")
    assert len(s) <= 40 and len(parts) == 3 and all(p and p == han(p) for p in parts)
    return s


def stages(raw, audit):
    # Trace.generate_many appends results in request order within each batch.
    cap = min(512, max(24, 3 * audit["gaps"]))
    assert cap not in (36, 320, 340)
    counters, result = Counter(), {}
    for item, tokens, limit in zip(raw["requests"], audit["lengths"], audit["limits"], strict=True):
        assert item["max_tokens"] == limit
        if item["stage"] == "fast":
            key = "direct"
        else:
            assert item["stage"] == "branch"
            lane = {36: "name", 320: "anchor", 340: "title", cap: "forward"}[limit]
            key = lane + str(2 if lane == "forward" else counters[lane])
            counters[lane] += 1
        assert key not in result
        result[key] = (cleaned(item["text"]), tokens)
    return result


def align(m, text):
    """Classify adjacent contiguous blanks on either edge. Keep distinct fill count."""
    v, n = m.strip("_"), m.count("_")
    candidates = set()
    best = len(v)
    for i in range(len(text) - len(m) + 1):
        span = text[i:i+len(m)]
        known, missing = (span[n:], span[:n]) if m.startswith("_") else (span[:-n], span[-n:])
        d = sum(a != b for a, b in zip(known, v, strict=True))
        best = min(best, d)
        if d == 0:
            candidates.add(missing)
    if candidates:
        return "unique" if len(candidates) == 1 else "multiple", candidates
    if v in text:
        return "context_only", candidates
    if len(text) < len(m):
        return "short", candidates
    return ("one_mismatch" if best == 1 else "many_mismatches"), candidates


def audit_file(path):
    blob = path.read_bytes()
    if not __debug__ or sha256(blob).hexdigest() != EXPORT:
        raise ValueError("Expected the approved Dev export and enabled assertions")
    raw = json.loads(blob)
    dev = json.loads((Path(__file__).resolve().parents[1] / "dev.json").read_bytes())
    rows = {i: x["runs"] for i, x in dev["questions"].items() if x["kind"] == "poem"}
    assert len(rows) == 56 and rows.keys() == raw.keys()
    status, costs, lengths, interventions = Counter(), defaultdict(Counter), defaultdict(Counter), Counter()
    by_tag, support, title_pairs = defaultdict(Counter), Counter(), Counter()
    filtered, overruling, unknown, named, margins = Counter(), Counter(), [], {}, defaultdict(list)
    candidates = defaultdict(dict)
    for i, row in raw.items():
        assert re.fullmatch(r"bank-\d\d-\d\d", i) and set(row["runs"]) == set(TAGS)
        m = mask(row["prompt"])
        n, visible = m.count("_"), m.strip("_")
        assert m in ("_" * n + visible, visible + "_" * n) and n and len(visible) >= 4
        prefix = m.startswith("_")
        direction = "prefix" if prefix else "suffix"

        def hidden(answer):
            text = han(answer)
            assert len(text) == len(m)
            assert (text[n:] if prefix else text[:-n]) == visible
            return text[:n] if prefix else text[-n:]

        positives = {hidden(r[k]) for r in row["runs"].values() for k in ("fast", "final")
                     if r[k + "_grade"] == "correct"}
        assert len(positives) <= 1
        if not positives:
            unknown.append(i)
        for tag, x in row["runs"].items():
            r = rows[i][tag]
            assert n == r["gaps"] and (x["fast_grade"], x["final_grade"]) == (r["fast"], r["final"])
            t = by_tag[tag]
            t[direction + "_fast"] += int(r["fast"] == "correct")
            t[direction + "_final"] += int(r["final"] == "correct")
            v = x["verify"]
            replies = stages(x, r)
            final = hidden(x["final"])
            assert (final in positives) == (r["final"] == "correct")
            if not positives:
                named.setdefault(i, dict(prefix=prefix, gaps=n, visible=len(visible)))
                named[i][tag] = dict(direct_delta=len(han(replies["direct"][0]))-n)
            if not v:
                assert not prefix and list(replies) == ["direct"] and final == han(replies["direct"][0])
                candidates[i][tag] = {final}
                continue
            assert v["missing_chars"] == final and v["origins"][final] == r["selected_origins"]
            pool = v["origins"]
            candidates[i][tag] = set(pool)
            t["extra_requests"] += r["n"] - 1
            t["extra_tokens"] += r["tokens"] - replies["direct"][1]
            if r["fast"] == "correct":
                support["already_correct_tokens"] += r["tokens"] - replies["direct"][1]
            names = [name(replies[k][0]) for k in ("name0", "name1")]
            distinct = next(a["distinct_names"] for a in v["attempts"] if "distinct_names" in a)
            assert len(set(names)) == distinct == sum(k.startswith("title") for k in replies)
            title_pairs["same" if distinct == 1 else "same_tail" if names[0].split("·")[-1]
                        == names[1].split("·")[-1] else "different_tail"] += 1
            fits = {}
            for key, (s, tokens) in replies.items():
                c = costs[key]
                c["requests"] += 1
                c["tokens"] += tokens
                if key.startswith("name"):
                    continue
                text = han(s)
                entered = {h for h, origins in pool.items() if key in origins}
                if key.startswith(("title", "anchor")):
                    label, choices = align(m, text)
                    status[label] += 1
                    if not choices:
                        support["unaligned_tokens"] += tokens
                    fits[key] = choices
                    assert len(choices) <= 1 and entered == choices
                else:
                    lengths[key][len(text) - n] += 1
                    assert entered == ({text} if len(text) == n else set())
                c["admitted"] += bool(entered)
                c["selected"] += key in r["selected_origins"]
                c["sole_rescue"] += (r["selected_origins"] == [key] and r["fast"] != "correct"
                                     and r["final"] == "correct")
                if any(p in text for p in positives) and not entered:
                    filtered[i] += 1
                    assert key == "anchor0" and r["fast"] == r["final"] == "correct"
                if r["final"] != "correct" and positives:
                    assert not any(p in text for p in positives)
            assert not fits.get("title1") or (fits["title1"] == fits["title0"]
                     and han(replies["title1"][0]) == han(replies["title0"][0]))
            assert all(set(origins) - {"title1"} for origins in pool.values())
            if v["verify_decision"] == "anchor_and_title":
                witnesses = {han(replies[k][0]) for k in pool[final] if k.startswith("anchor")}
                assert witnesses & {han(replies[k][0]) for k in pool[final] if k.startswith("title")}
                support["identical_cross_route_body"] += 1
            if han(replies["direct"][0]) == han(replies["forward2"][0]) and "direct" in r["origins"]:
                support["same_direct_and_retry"] += 1
                support["both_wrong"] += r["fast"] == "wrong"
                support["rescued_despite_same"] += r["fast"] == "wrong" and r["final"] == "correct"
            scores = v["scores"]
            if scores:
                assert len(scores) == 2 and set(scores) == set(pool)
                delta = scores[final] - next(y for k, y in scores.items() if k != final)
                margins[i].append(round(delta, 5))
                if delta < 0:
                    assert v["verify_decision"] == "anchor_and_title" and r["final"] == "correct"
                    overruling[i] += 1
            if not positives:
                longest = max(SequenceMatcher(None, visible, han(replies[key][0]), autojunk=False)
                              .find_longest_match().size for key in fits)
                named[i][tag].update(forward_delta=len(han(replies["forward2"][0]))-n,
                                     full_aligned=sum(map(len, fits.values())),
                                     longest_known_match=longest,
                                     first_echo=visible == han(replies["anchor0"][0]))
            if "anchor0" in r["origins"] and "anchor0" not in r["selected_origins"]:
                other_fill = next(h for h, origins in pool.items() if "anchor0" in origins)
                support["discarded_anchor0_positions_different"] += sum(a != b for a,b in zip(final,other_fill))
        for baseline, extra in zip(TAGS[:2], TAGS[2:], strict=True):
            if rows[i][extra]["proposal"]:
                t = by_tag[extra]
                r = rows[i][extra]
                current = stages(row["runs"][extra], r)
                removed = [v for k, (_, v) in current.items() if k in ("name1", "title1")]
                t["tokens_without_second_title"] += sum(removed)
                t["requests_without_second_title"] += len(removed)
                if any(a.get("alternate") for a in r["attempts"]):
                    old = stages(row["runs"][baseline], rows[i][baseline])
                    t["old_anchor_added_tokens"] += old["anchor1"][1]
                    t["old_anchor_added_calls"] += 1
                    if r["options"] == 1 and not any(k.startswith(("anchor", "title")) for k in r["origins"]):
                        t["conditional_old_anchor_tokens"] += old["anchor1"][1]
                        t["conditional_old_anchor_calls"] += 1
            for a, b in ((baseline, extra), (extra, baseline)):
                other = row["runs"][b]["verify"]
                add = {h for h, origins in other.get("origins", {}).items() if "anchor1" in origins}
                diff = add - candidates[i][a]
                if diff:
                    assert diff <= positives and row["runs"][a]["final_grade"] == "wrong"
                    interventions[a + "_" + i] += len(diff)
    assert sum(status.values()) == 458 and len(unknown) == 4
    return dict(unknown=sorted(unknown), failed_recall=named, by_tag=by_tag, reviewed_cost=costs,
                matching=status, filtered_positive=filtered, common=support, titles=title_pairs,
                direct_length_deltas=lengths, signed_margins=margins, score_overridden=overruling,
                extra_candidate_only=interventions)


if __name__ == "__main__":
    print(json.dumps(audit_file(Path(sys.argv[1])), ensure_ascii=True, indent=2))
