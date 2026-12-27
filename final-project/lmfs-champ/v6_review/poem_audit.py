"""Post-hoc Dev-only scoring analysis. No inference, reconstruction service, or training export."""

import json, statistics, sys, math, hashlib
from pathlib import Path
from collections import Counter, defaultdict

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root))
from contracts.build_split_manifest import source_paths, read_cards
from contracts.prompt_protocol import strip_non_cjk as zh, extract_poem_skeleton


def read(f):
    return json.loads(f.read_text("utf8"))


def quant(a, p=0.95):
    return sorted(a)[math.ceil(len(a) * p) - 1]


def stats(rows):
    chosen = [r for r in rows if not r["correct"] and not r["empty"]]
    assert all(r["chosen"] is not None for r in chosen)
    dist = [r["gens"][r["chosen"]]["dist"] for r in chosen]
    return dict(
        n=len(rows),
        fast=sum(t["fast"] for t in rows),
        correct=sum(t["correct"] for t in rows),
        empty=sum(t["empty"] for t in rows),
        nonempty_wrong=len(chosen),
        median_blanks=statistics.median(r["n"] for r in rows),
        dist_1=sum(d == 1 for d in dist),
        dist_2_4=sum(2 <= d <= 4 for d in dist),
        dist_5_9=sum(5 <= d <= 9 for d in dist),
        dist_10_plus=sum(d >= 10 for d in dist),
        first_mismatch_lt_4=sum(r["prefix"] < 4 for r in chosen),
        final_p95_ms=quant([r["final_ms"] for r in rows]),
    )


def report():
    v = root / "v5"
    obs = read(here / "poem_observations.json")
    run = read(v / "evidence/b4_run/e2/dev28/dev_v41_run.json")
    assert obs["model_manifest"] == run["model_checkpoint_hash"] and run["split"] == "dev"
    assert not run["locked_holdout_requests"] and not run["calib_requests"]
    book_path = v / "raw/shijing.json"
    assert (
        hashlib.sha256(book_path.read_bytes()).hexdigest()
        == "3c7ca54d59424542ada99adfcc85420287fbbd5c8a511e9baf705cb2b04051e7"
    )
    book = read(book_path)
    by_title = defaultdict(list)
    for rec in book:
        by_title[rec["title"]].append(zh("".join(rec["content"])))

    def batch(path):
        return [
            r
            for l in (v / path).read_text("utf8").splitlines()
            if l.strip() and (r := json.loads(l))["kind"] == "poem"
        ]

    sets = {
        name: batch(path)
        for name, path in [
            ("S2", "s2/train.jsonl"),
            ("A3", "only_arc.jsonl"),
            ("B4", "evidence/b4/train.jsonl"),
        ]
    }
    trained = {r["meta"]["group_id"].split(":")[-1] for arr in sets.values() for r in arr}
    m = read(root / "contracts/split_manifest.json")
    banks = source_paths()[0]
    dev = m["splits"]["dev"]
    assert len(dev) == len(set(dev)) == 28 and set(dev).isdisjoint(
        m["splits"]["calib"] + m["splits"]["locked_holdout"]
    )
    poems = {}
    for bank in dev:
        for i, row in enumerate(read_cards(banks / bank / "cards.json", m["bank_sha256"][bank]), 1):
            if row["kind"] == "poem":
                poems[f"bank-{bank}-{i:02}"] = row
    rows = obs["poems"]
    assert len(rows) == len(poems) == 56 and set(poems) == {r["id"] for r in rows}
    sub = defaultdict(list)
    for t in rows:
        row = poems[t["id"]]
        title, body = row["reference"].strip().split("\n待填部分\n")
        gap, full = body.split("\n完整原文\n")
        # Mirror the frozen evaluation normalizer. These strings are never sent to a solver.
        if title == "《国风·卫风·木瓜》":
            full = full.replace("投我以木李，报之以琼九。", "投我以木李，报之以琼玖。")
        title = title.strip("《》").split("·")[-1]
        sk = extract_poem_skeleton(row["prompt"])
        assert (
            sk.has_prefix_blanks != sk.has_suffix_blanks
            and sk.missing_count == t["n"] == len(zh(gap)) == t["expected"]
        )
        assert extract_poem_skeleton(row["hint"]).missing_count + 3 == sk.missing_count
        direction = "missing_start" if sk.has_prefix_blanks else "missing_end"
        sub[direction].append(t)
        sub["trained_title" if title in trained else "other_title"].append(t)
        sub["source_agrees" if zh(full) in by_title[title] else "source_differs"].append(t)
    train_count = Counter()
    for row in sets["B4"]:
        sk = extract_poem_skeleton(row["prompt"])
        train_count[
            (
                "recall"
                if row["meta"]["mode"] == "recall"
                else "missing_start" if sk.has_prefix_blanks else "missing_end"
            )
        ] += 1
    rep = [r for r in rows if len(r["gens"]) > 1]
    noans = [g for r in rows if r["empty"] for g in r["gens"]]
    allgens = [g for r in rows for g in r["gens"]]
    assert len(rep) == 10 and len(noans) == 28 and sum(t["correct"] for t in rows) == 32
    dec = obs["header"]["body"] + obs["header"]["tied_embeddings"]
    config = read(v / "evidence/candidate_v5_B4E2/model/config.json")["text_config"]
    layers = Counter(config["layer_types"])
    kv = layers["full_attention"] * 2 * config["num_key_value_heads"] * config["head_dim"] * 2
    state = (
        layers["linear_attention"]
        * config["linear_num_value_heads"]
        * config["linear_key_head_dim"]
        * config["linear_value_head_dim"]
        * 4
    )
    assert config["mamba_ssm_dtype"] == "float32" and config["tie_word_embeddings"]
    assert config["vocab_size"] * config["hidden_size"] * 2 == obs["header"]["tied_embeddings"]

    # Historical repair times are used only for sensitivity analysis; no concurrent runs.
    def replay(row, factor):
        ms = [g["ms"] for g in row["gens"][1:]]
        return row["final_ms"] - sum(ms) + factor * max(ms, default=0)

    hw = {
        device: dict(GBps=b, ms_per_step=round(dec / b / 1e6, 3), decode_steps_s=round(b * 1e9 / dec, 1))
        for device, b in [("A100_80_PCIe", 1935), ("A100_80_SXM", 2039), ("H100_SXM", 3350)]
    }
    return dict(
        overall=stats(rows),
        by_group={k: stats(p) for k, p in sub.items()},
        training=dict(
            books=len(book),
            title_count=len(by_title),
            duplicate_titles=sum(len(s) > 1 for s in by_title.values()),
            title_groups=len(trained),
            source_chars=sum(len(s) for docs in by_title.values() for s in docs),
            B4=train_count,
        ),
        retries=dict(
            items=len(rep),
            all_reasons=Counter(g["reason"] for g in allgens),
            empty_reasons=Counter(g["reason"] for g in noans),
            empty_short=sum(g["delta"] < 0 for g in noans),
            empty_long=sum(g["delta"] > 0 for g in noans),
            wrong_with_exact_substring=sum(
                any(g["substring"] for g in r["gens"]) for r in rows if not r["correct"]
            ),
            repair_sum_median_ms=statistics.median(sum(g["ms"] for g in r["gens"][1:]) for r in rep),
            longest_repair_median_ms=statistics.median(max(g["ms"] for g in r["gens"][1:]) for r in rep),
        ),
        parallel_repair_estimated_p95_ms={
            str(factor): quant([replay(r, factor) for r in rows]) for factor in [1, 1.25, 1.5, 2]
        },
        state_estimate=dict(layers=layers, full_kv_bytes_per_token=kv, gdn_fp32_one_state_bytes=state),
        history=obs["history"],
        weight_only_model_not_benchmark=dict(decode_bytes=dec, estimates=hw),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Requires assertions")
    results = report()
    (here / "poem_breakdown.json").write_text(json.dumps(results, indent=2) + "\n", "utf8")
    for key in ["overall", "training", "retries", "weight_only_model_not_benchmark"]:
        print(key, results[key])
    print(results["by_group"]["missing_start"], results["by_group"]["missing_end"])
