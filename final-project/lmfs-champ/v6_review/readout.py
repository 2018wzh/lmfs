"""Read aggregate training metadata and paired, local Dev summaries only. No model calls."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
V5 = HERE.parent / "v5"
E = V5 / "evidence"


def read(p):
    return json.loads(p.read_text("utf8"))


def training():
    stages = {}
    for stage, path in [
        ("pilot", "train.jsonl"),
        ("full2", "s2/train.jsonl"),
        ("arc_only", "only_arc.jsonl"),
        ("b4_run", "evidence/b4/train.jsonl"),
    ]:
        raw = (V5 / path).read_bytes()
        rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
        images = {r["image"]: r["meta"]["image_sha256"] for r in rows if r["image"]}
        digest = sha256(b"train.jsonl\0" + sha256(raw).digest())
        for name in sorted(images):
            digest.update(name.encode() + b"\0" + bytes.fromhex(images[name]))
        assert digest.hexdigest() == read(E / stage / "report.json")["dataset_hash"]
        cast = [r for r in rows if r["kind"] == "cast"]
        stages[stage] = dict(
            rows=len(rows),
            cast_rows=len(cast),
            franchise=Counter(x["meta"]["franchise"] for x in cast),
            unique_characters=len({r["meta"]["character_id"] for r in cast}),
            pick_rows=sum(r["prompt"].startswith("[PICK]") for r in rows),
        )
    return stages


def paired():
    result = {}
    keys = ["arc", "math", "picture", "riddle", "poem", "code", "cast"]
    paths = {"S0": "pilot", "A3": "arc_only", "B4E2": "b4_run/e2"}
    scores = {}
    settings = None
    shared = read(E / "pilot/merge.json")["merged"]
    for name, stage in paths.items():
        p = E / stage
        cfg = read(p / "dev28/dev_v41_run.json")
        s = read(p / "dev28/dev_v41_summary.json")
        merge = read(p / "merge.json")
        assert cfg["model_checkpoint_hash"] == merge["merged"]["sha256"]
        assert name == "S0" or merge["base"] == shared
        assert s["snapshot"] == "local_bank_sha256" and cfg["split"] == "dev"
        assert not s["calib_requests"] and not s["locked_holdout_requests"]
        assert len(set(s["unique_ids"])) == 448
        st = [s["unique_ids"]] + [
            cfg[k]
            for k in (
                "dtype",
                "max_model_len",
                "concurrency",
                "vllm_version",
                "use_w7c_guards",
                "enable_arc_cpu_solver",
                "prompt_protocol_version",
                "chat_template_hash",
                "tokenizer_hash",
                "processor_hash",
            )
        ]
        if settings is None:
            settings = st
        assert st == settings
        scores[name] = {k: s["by_kind"][k]["final_correct"] for k in keys}
    result["dev_summary"] = scores
    result["post_hoc"] = []
    for route in (
        {},
        {"math": "A3"},
        {"math": "A3", "arc": "A3"},
        {"math": "A3", "arc": "A3", "riddle": "S0"},
    ):
        chosen = {k: scores[route.get(k, "B4E2")][k] for k in keys}
        pts = sum(n * (15 if k in ("code", "cast") else 10) for k, n in chosen.items())
        result["post_hoc"].append(
            dict(changes_from_B4E2=route, correct=sum(chosen.values()), weighted=round(pts / 28, 4))
        )
    math = {}
    for name, run in [("A3", "20261224-005557"), ("B4E2", "20261224-021907")]:
        live = E / "live" / ("run-" + run)

        def get(file):
            s = read(live / file)
            assert s["split"] == "dev" and not s["calib_requests"] and not s["locked_holdout_requests"]
            return s

        math[name] = {r["id"]: r for r in get("w9e3_math_k1_vs_k4_help.json")["per_card"]}
        roles = get("cast_controls.json")["per_question"]
        assert len(roles) == len(math[name]) == 56
        stat = {}
        for agrees in [True, False]:
            ranks = []
            for row in roles:
                if row["control1_option_shuffle"]["same_character_as_orig"] != agrees:
                    continue
                scores9 = row["original"]["logprobs"]
                ranks.append(1 + sorted(range(9), key=lambda j: -scores9[j]).index(row["target_index"]))
            stat["same" if agrees else "changed"] = dict(
                count=len(ranks), correct=ranks.count(1), rank_2_or_3=sum(k in (2, 3) for k in ranks)
            )
        result[name + "_cast_shuffle"] = stat
        cases = [r for r in math[name].values() if r["c_help_used"]]
        result[name + "_help"] = dict(
            uses=len(cases),
            rescues=sum(r["c_fused_ok"] and not r["c_no_help_ok"] for r in cases),
            regressions=sum(not r["c_fused_ok"] and r["c_no_help_ok"] for r in cases),
        )
    assert set(math["A3"]) == set(math["B4E2"])
    result["math_k4_no_help"] = Counter(
        "both" if a and b else "A3_only" if a else "B4E2_only" if b else "neither"
        for a, b in [(math["A3"][k]["c_no_help_ok"], math["B4E2"][k]["c_no_help_ok"]) for k in math["A3"]]
    )
    return result


if __name__ == "__main__":
    assert __debug__
    result = dict(training=training(), dev=paired())
    (HERE / "evidence.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8")
    print(result["training"], result["dev"]["math_k4_no_help"])
