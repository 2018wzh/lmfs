import json
import math
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"d:\Workspace\lmfs\lmfs-champ")
V3_JSONL = ROOT / "reports/w9_v3_eval/v3_gate_b_object_384.jsonl"
V25_EF_JSONL = ROOT / "reports/w9_wave17/w9f3_stage2_unseen48_576.jsonl"
V25_AEF_JSONL = ROOT / "reports/w9_wave2/w9f4_adaptive_ef_192.jsonl"
OUT_JSON = ROOT / "reports/w9_v3_eval/v3_gate_b_paired_vs_v25.json"

N_BOOT = 2000
SEED = 42


def load_jsonl(path: Path, strategy: str | None = None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if strategy is None or r.get("strategy") == strategy:
                rows.append(r)
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    w = sum(1 for r in rows if r.get("outcome") == "win")
    l = sum(1 for r in rows if r.get("outcome") == "loss")
    u = sum(1 for r in rows if r.get("outcome") not in ("win", "loss"))
    mean_net = sum(float(r.get("net_score", 0.0)) for r in rows) / n if n else 0.0

    def subset(opp: str) -> dict:
        sub = [r for r in rows if r.get("opponent") == opp]
        sn = len(sub)
        sw = sum(1 for r in sub if r.get("outcome") == "win")
        sl = sum(1 for r in sub if r.get("outcome") == "loss")
        su = sum(1 for r in sub if r.get("outcome") not in ("win", "loss"))
        snet = sum(float(r.get("net_score", 0.0)) for r in sub) / sn if sn else 0.0
        return {
            "n": sn,
            "w": sw,
            "l": sl,
            "u": su,
            "win_rate": round(sw / sn, 4) if sn else 0.0,
            "mean_net_score": round(snet, 4),
        }

    loss_zero_guess = sum(
        1 for r in rows
        if r.get("outcome") == "loss" and int(r.get("student_guess_count", 0)) == 0
    )
    total_inapp = sum(int(r.get("inappropriate_count", 0)) for r in rows)
    total_asks = sum(int(r.get("student_ask_count", 0)) for r in rows)
    all_walls = [float(x) for r in rows for x in (r.get("turn_wall_ms") or [])]
    avg_wall_ms = sum(all_walls) / len(all_walls) if all_walls else 0.0
    degraded_games = sum(1 for r in rows if int(r.get("degraded_turns", 0)) > 0)
    total_degraded_turns = sum(int(r.get("degraded_turns", 0)) for r in rows)

    return {
        "n": n,
        "w": w,
        "l": l,
        "u": u,
        "win_rate": round(w / n, 4) if n else 0.0,
        "mean_net_score": round(mean_net, 4),
        "vs_asker": subset("asker"),
        "vs_guesser": subset("guesser"),
        "loss_with_zero_guesses": loss_zero_guess,
        "inappropriate_total": total_inapp,
        "student_ask_total": total_asks,
        "inappropriate_rate": round(total_inapp / total_asks, 4) if total_asks else 0.0,
        "avg_turn_wall_ms": round(avg_wall_ms, 2),
        "degraded_games": degraded_games,
        "degraded_turns": total_degraded_turns,
    }


def paired_compare(cand_rows: list[dict], base_rows: list[dict], label: str) -> dict:
    def key(r: dict):
        return (r["target_name"], r["opponent"], r["seat"])

    cmap = {key(r): r for r in cand_rows}
    bmap = {key(r): r for r in base_rows}
    common = sorted(set(cmap) & set(bmap))
    assert len(common) == len(cand_rows) == len(bmap), (
        f"{label}: key mismatch common={len(common)} cand={len(cand_rows)} base={len(bmap)}"
    )

    by_target = defaultdict(list)
    better = worse = ties = 0
    for k in common:
        d = float(cmap[k]["net_score"]) - float(bmap[k]["net_score"])
        by_target[k[0]].append(d)
        if d > 0:
            better += 1
        elif d < 0:
            worse += 1
        else:
            ties += 1

    targets = sorted(by_target.keys())
    n_t = len(targets)
    all_diffs = [d for t in targets for d in by_target[t]]
    mean_delta = sum(all_diffs) / len(all_diffs)

    win_diffs = [
        (1.0 if cmap[k]["outcome"] == "win" else 0.0) - (1.0 if bmap[k]["outcome"] == "win" else 0.0)
        for k in common
    ]
    win_rate_delta = sum(win_diffs) / len(win_diffs)

    rng = random.Random(SEED)
    boot_means = []
    for _ in range(N_BOOT):
        sampled = [rng.choice(targets) for _ in range(n_t)]
        vals = [d for t in sampled for d in by_target[t]]
        boot_means.append(sum(vals) / len(vals))
    boot_means.sort()
    lo = boot_means[int(0.025 * N_BOOT)]
    hi = boot_means[int(0.975 * N_BOOT) - 1]

    # Also compute per-opponent paired delta
    opp_deltas = {}
    for opp in ("asker", "guesser"):
        sub_k = [k for k in common if k[1] == opp]
        if sub_k:
            sub_d = [float(cmap[k]["net_score"]) - float(bmap[k]["net_score"]) for k in sub_k]
            sub_w = [
                (1.0 if cmap[k]["outcome"] == "win" else 0.0) - (1.0 if bmap[k]["outcome"] == "win" else 0.0)
                for k in sub_k
            ]
            opp_deltas[opp] = {
                "n": len(sub_k),
                "mean_net_delta": round(sum(sub_d) / len(sub_d), 4),
                "win_rate_delta": round(sum(sub_w) / len(sub_w), 4),
            }

    return {
        "label": label,
        "n_pairs": len(common),
        "n_targets": n_t,
        "mean_net_delta": round(mean_delta, 4),
        "ci95_net_delta": [round(lo, 4), round(hi, 4)],
        "win_rate_delta": round(win_rate_delta, 4),
        "better": better,
        "worse": worse,
        "ties": ties,
        "by_opponent": opp_deltas,
    }


def main():
    v3_ef = load_jsonl(V3_JSONL, "Entropy-first")
    v3_aef = load_jsonl(V3_JSONL, "Adaptive-EF")
    v25_ef = load_jsonl(V25_EF_JSONL, "Entropy-first")
    v25_aef = load_jsonl(V25_AEF_JSONL, "Adaptive-EF")

    s_v3_ef = summarize(v3_ef)
    s_v3_aef = summarize(v3_aef)
    s_v25_ef = summarize(v25_ef)
    s_v25_aef = summarize(v25_aef)

    p_ef_vs_v25_ef = paired_compare(v3_ef, v25_ef, "V3_EF_vs_V25_EF")
    p_aef_vs_v25_aef = paired_compare(v3_aef, v25_aef, "V3_AEF_vs_V25_AEF")
    p_aef_vs_ef_v3 = paired_compare(v3_aef, v3_ef, "V3_AEF_vs_V3_EF")

    # R12 Gate V3-C composite proxy:
    # Delta_total = Delta_S_seven + 2 * Delta_J_Object
    # Zero-D4 / zero-CodeT: Delta_S_seven = 84.46 - 78.93 = +5.53
    # With High-T CodeT (+2.14) + ARC shared-4s (+1.07): Delta_S_seven = +8.74
    d_seven_raw = 84.46 - 78.93
    d_seven_stack = d_seven_raw + 2.14 + 1.07

    d_obj_ef = p_ef_vs_v25_ef["mean_net_delta"]
    d_obj_aef = p_aef_vs_v25_aef["mean_net_delta"]

    gate_c = {
        "delta_s_seven_raw": round(d_seven_raw, 4),
        "delta_s_seven_with_codet_and_arc4s": round(d_seven_stack, 4),
        "note": "Delta_total = Delta_S_seven + 2 * Delta_J_Object (R12 Gate V3-C composite proxy)",
        "vs_v25_ef": {
            "delta_j_object": round(d_obj_ef, 4),
            "delta_total_raw": round(d_seven_raw + 2.0 * d_obj_ef, 4),
            "delta_total_with_stack": round(d_seven_stack + 2.0 * d_obj_ef, 4),
        },
        "vs_v25_aef": {
            "delta_j_object": round(d_obj_aef, 4),
            "delta_total_raw": round(d_seven_raw + 2.0 * d_obj_aef, 4),
            "delta_total_with_stack": round(d_seven_stack + 2.0 * d_obj_aef, 4),
        },
    }

    report = {
        "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "clustered_by": "target_name"},
        "summaries": {
            "v3_ef": s_v3_ef,
            "v3_aef": s_v3_aef,
            "v25_ef": s_v25_ef,
            "v25_aef": s_v25_aef,
        },
        "paired": {
            "v3_ef_vs_v25_ef": p_ef_vs_v25_ef,
            "v3_aef_vs_v25_aef": p_aef_vs_v25_aef,
            "v3_aef_vs_v3_ef": p_aef_vs_ef_v3,
        },
        "gate_v3_c_composite": gate_c,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
