"""Read-only suffix for remote_review.py. Only anonymous diagnostics go to stdout."""


def cast_metrics(row):
    assert row["kind"] == "cast" and row["final_grade"] in ("correct", "wrong")
    d = row["diagnostics"]
    tiles = d["visible_tiles"]
    assert len(set(tiles)) == len(tiles) == 2 and all(type(t) == int and 1 <= t <= 9 for t in tiles)
    m = d["cast_multi"]
    names, rows = m["candidates"], m["per_shift_probs"]
    assert len(names) == len(set(names)) == 9 and len(rows) == m["valid_orders"] == 3
    assert not m["missing_orders"] and not m.get("alt_shift_probs")
    assert all(set(p) == set(names) and math.isclose(sum(p.values()), 1.0)
               and all(math.isfinite(x) and 0 <= x <= 1 for x in p.values()) for p in rows)
    scores = {n: sum(p[n] for p in rows) / 3 for n in names}
    assert all(abs(scores[n] - m["label_scores"][n]) < 1e-10 for n in names)
    ranking = sorted(names, key=scores.get, reverse=True)
    first = ranking[0]
    assert first == row["fast"] == row["final"] and row["fast_grade"] == row["final_grade"]
    orders = [sorted(names, key=p.get, reverse=True) for p in rows]
    winners = [s[0] for s in orders]
    assert winners == m["per_shift_top1"] and winners.count(first) == m["agreement_3way"]
    same = len(set(winners)) == 1
    stable = len({frozenset(s[:2]) for s in orders}) == 1
    assert same == (not m["disagreement"]) and stable == m["top2_stable"]
    margin = scores[first] - scores[ranking[1]]
    assert abs(margin - m["margin"]) < 1e-10
    per_gap = [p[s[0]] - p[s[1]] for s, p in zip(orders, rows)]
    omit = []
    for j in range(3):
        sums = {n: sum(p[n] for i, p in enumerate(rows) if i != j) for n in names}
        order = sorted(names, key=sums.get, reverse=True)
        omit.append(0 if sums[order[0]] == sums[order[1]] else 1 if order[0] == first else -1)
    alt = m["cast_alt"]
    decision = alt["decision"]
    assert decision in ("protected", "confirmed", "unconfirmed")
    assert (decision == "protected") == same
    views, results = ev(row, "visual_view"), ev(row, "visual_result")
    if same:
        assert not views and not results and alt["valid_orders"] == 0
    else:
        assert len(views) == 1 and views[0]["layout"] == "visible_tiles"
        assert views[0]["status"] == "prepared" and views[0]["trigger"] == "complementary_orders"
        assert all(e["status"] == "ok" and e["task"] == "cast" for e in results)
        assert alt["valid_orders"] == 3 and abs(alt["base_margin"] - margin) < 1e-10
    assert len(row["requests"]) == 3 + alt["valid_orders"]
    assert all(t["stage"] == "score" for t in row["requests"])
    # No names, letter choices, text, unredacted identifiers, or score vectors.
    return dict(tiles=tiles, hit=row["final_grade"] == "correct", votes=winners.count(first),
                distinct=len(set(winners)), tied=sum(g == 0 for g in per_gap),
                stable=stable, top2_support=sum(first in s[:2] for s in orders),
                unique_seconds=len({s[1] for s in orders}),
                gap=round(margin, 6),
                gap_min=round(min(per_gap), 6), gap_max=round(max(per_gap), 6),
                jsd=round(m["jsd"], 6), omit_same=omit.count(1), omit_tied=omit.count(0),
                omit_changed=omit.count(-1), decision=decision, valid_extra=alt["valid_orders"],
                view_ready=len(views), result_ok=len(results), extra_ms=alt.get("elapsed_ms", 0),
                total_ms=round(row["final_ms"], 1))


def cast_export():
    out = {}
    for key, left, right in pairs("cast"):
        assert re.fullmatch("[0-9a-f]{12}", key)
        dl, dr = left["diagnostics"], right["diagnostics"]
        ml, mr = dl["cast_multi"], dr["cast_multi"]
        assert dl["masked_image_sha256"] == dr["masked_image_sha256"]
        assert ml["candidates"] == mr["candidates"]
        out[key] = dict(a=cast_metrics(left), b=cast_metrics(right),
                        equal_final=left["final"] == right["final"],
                        equal_votes=ml["per_shift_top1"] == mr["per_shift_top1"],
                        equal_probabilities=ml["per_shift_probs"] == mr["per_shift_probs"])
    assert len(out) == 56
    return out


print(json.dumps(cast_export(), separators=(",", ":"), allow_nan=False))
