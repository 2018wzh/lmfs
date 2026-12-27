"""Offline train-only audit. Emit counts and line references, never source or assertions."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
V5 = V6.parent / "v5"
sys.path.insert(0, str(HERE / "runtime"))

from contracts.prompt_protocol import strip_markdown_fences
from harness import code_codet as ct
from harness import sandbox


FILES = {
    "q4_text": V5 / "q4_text/train.jsonl",
    "replay": V5 / "replay/train.jsonl",
    "boundary": V6 / "code_boundary.jsonl",
    "pool": V6 / "verified_asserts.jsonl",
    "teacher": HERE / "teacher_counterexamples.jsonl",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(name):
    rows = {}
    for n, line in enumerate(FILES[name].read_text("utf-8").splitlines(), 1):
        item = json.loads(line)
        if name in ("q4_text", "replay"):
            require(item["meta"]["split"] == "train", "unexpected source split")
            if item["prefix"] != "[CODE]":
                continue
            require(item["kind"] == "code" and item["meta"]["tests"], "missing train probes")
        require(item["id"] not in rows, f"duplicate {name} ID")
        rows[item["id"]] = dict(item, line_number=n)
    return rows


def checked_ast(src, name):
    if not src or sandbox.check_ast_compliance(src):
        return None
    tree = ast.parse(src)
    if not all(isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for n in tree.body):
        return None
    if not any(isinstance(n, ast.FunctionDef) and n.name == name for n in tree.body):
        return None
    return ast.dump(tree)


def input_keys(lines, name, params):
    return {
        ct._input_key(call, params)
        for line in lines for call in ast.walk(ast.parse(line))
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == name
    }


def matrix(pool, programs, lines):
    """Only the runtime worker may execute a program. An incomplete row is never a failure vote."""
    if not lines:
        return [{} for _ in programs]
    raw = pool.verify_code_matrix(programs, lines, timeout_s=4, total_timeout_s=5)
    rows = ct._normalize_matrix_result(raw, len(programs), len(lines))
    require(not any(row["crash"] for row in rows), "incomplete sandbox matrix")
    return [dict(zip(lines, (cell["passed"] for cell in row["results"]))) for row in rows]


def main():
    for module in (ct, sandbox):
        require(Path(module.__file__).resolve().parent == HERE / "runtime/harness", "wrong runtime")
    q4, replay, old, archive, new = (read(k) for k in FILES)
    require(not q4.keys() & replay.keys(), "overlapping train ID")
    train = q4 | replay
    require(len(train) == 388 and train.keys() == old.keys(), "boundary/train mismatch")
    require(len(new) == 364 and new.keys() == {k for k, j in old.items() if j.get("plain")}, "teacher IDs")
    require(archive.keys() <= new.keys() and all(r["source"] == "training_only" for r in archive.values()),
            "unmatched historical pool")
    require(all(sha(train[k]["prompt"].encode()) == r["source_hash"] for k, r in new.items()), "source hash")

    audit = Counter()
    pools = {k: Counter() for k in ("teacher", "boundary", "archive")}
    catches = {k: set() for k in pools}
    dedup = Counter()
    merged = Counter()
    drops = Counter()
    selected = []
    with sandbox.SandboxPool(2) as pool:
        for ident, job in new.items():
            row = train[ident]
            sig = ct._signature(row["prompt"])
            require(sig is not None, "signature unavailable")
            params = tuple(p.arg for p in (*sig.args.posonlyargs, *sig.args.args))
            name = sig.name
            target = row["target"]
            proposed = strip_markdown_fences(old[ident]["plain"]).strip()
            ref_ast, prop_ast = checked_ast(target, name), checked_ast(proposed, name)
            require(ref_ast is not None, "unsupported reference")
            probes = row["meta"]["tests"]
            programs = [target, proposed] if prop_ast else [target]
            baseline = matrix(pool, programs, probes)
            ref_pass = all(baseline[0].values())
            prop_pass = bool(prop_ast and all(baseline[1].values()))
            known_failure = bool(prop_ast and not prop_pass)
            distinct = bool(prop_ast and prop_ast != ref_ast)
            audit["reference_passes_train"] += ref_pass
            audit["proposal_passes_train"] += prop_pass
            audit["proposal_fails_train"] += known_failure
            audit["proposal_unusable"] += not prop_ast
            audit["both_pass_train_distinct_ast"] += ref_pass and prop_pass and distinct
            audit["proposal_truncated_in_teacher_prompt"] += len(old[ident]["plain"].strip()) > 1500
            seen = input_keys(probes, name, params)
            raw = {
                "teacher": ct._extract_assert_lines(job["tests"]),
                "boundary": ct._extract_assert_lines(old[ident]["tests"]),
                "archive": archive.get(ident, {}).get("tests", []),
            }

            def filtered(lines):
                return ct.filter_generated_asserts(lines, name, len(params),
                                                   parameters=params, seen_inputs=set(seen))

            kept = {}
            for label, lines in raw.items():
                specs, rejected = filtered(lines)
                kept[label] = [spec.line for spec in specs]
                pools[label]["raw_assert_lines"] += len(lines)
                pools[label]["filtered"] += len(specs)
                if label == "teacher":
                    drops.update(e["reason"] for e in rejected)

            # Hold format/arity/literal rules and the train exclusions fixed.
            # Replay one local seen-set per batch, then a joint conflict-aware pass.
            joint, _ = filtered(raw["boundary"] + raw["teacher"])
            a, b = (input_keys(kept[k], name, params) for k in ("boundary", "teacher"))
            dedup["separate"] += len(a) + len(b)
            dedup["same_input_across_batches"] += len(a & b)
            dedup["joint"] += len(joint)
            dedup["rows_changed"] += len(joint) != len(a) + len(b)
            dedup["conflicting_inputs"] += len(a | b) - len(joint)

            union = list(dict.fromkeys(line for batch in kept.values() for line in batch))
            outcomes = matrix(pool, programs, union)
            prior = input_keys(raw["archive"], name, params)
            lines_by_number = {}
            for no, line in enumerate(job["tests"].splitlines(), 1):
                lines_by_number.setdefault(line.strip(), no)
            index = {"teacher_jsonl_line": job["line_number"], "source_hash": job["source_hash"]}
            verified = {}
            for label, lines in kept.items():
                stats = pools[label]
                ref_ok = {t for t in lines if ref_pass and outcomes[0][t]}
                prop_ok = {t for t in lines if prop_ast and outcomes[1][t]}
                both = ref_ok & prop_ok if prop_pass else set()
                verified[label] = input_keys(both, name, params)
                rejected = ref_ok - prop_ok if prop_ast else set()
                stats["reference_pass"] += len(ref_ok)
                stats["both_pass"] += len(both)
                stats["both_pass_tasks"] += bool(both)
                stats["both_pass_tasks_2plus"] += len(both) >= 2
                stats["both_pass_distinct_ast"] += len(both) if distinct else 0
                stats["known_failure_detecting_tests"] += len(rejected) if known_failure else 0
                stats["passing_pair_disagreements"] += len(rejected) if prop_pass else 0
                stats["passing_pair_disagreement_tasks"] += bool(prop_pass and rejected)
                if known_failure and rejected:
                    catches[label].add(ident)
                if label != "teacher":
                    continue
                novel = {t for t in both if not (input_keys([t], name, params) & prior)}
                stats["overlap_archive_inputs"] += len(both - novel)
                stats["novel_inputs"] += len(novel)
                stats["novel_tasks"] += bool(novel)
                stats["novel_distinct_ast_inputs"] += len(novel) if distinct else 0
                stats["novel_distinct_ast_tasks"] += bool(distinct and novel)
                stats["novel_distinct_ast_tasks_2plus"] += distinct and len(novel) >= 2
                stats["novel_distinct_ast_new_tasks"] += bool(distinct and novel and ident not in archive)
                if distinct and novel:
                    index["novel_agreement_lines"] = sorted(lines_by_number[t] for t in novel)
                if known_failure and rejected:
                    index["known_failure_lines"] = sorted(lines_by_number[t] for t in rejected)
            combined = verified["teacher"] | verified["archive"]
            merged["both_pass"] += len(combined)
            merged["tasks"] += bool(combined)
            merged["tasks_2plus"] += len(combined) >= 2
            merged["both_pass_distinct_ast"] += len(combined) if distinct else 0
            merged["tasks_2plus_distinct_ast"] += distinct and len(combined) >= 2
            if "novel_agreement_lines" in index or "known_failure_lines" in index:
                selected.append(index)

    for key, detected in catches.items():
        pools[key]["known_failure_tasks_detected"] = len(detected)
    require(sum(len(r.get("novel_agreement_lines", [])) for r in selected)
            == pools["teacher"]["novel_distinct_ast_inputs"], "missing agreement index")
    require(sum(len(r.get("known_failure_lines", [])) for r in selected)
            == pools["teacher"]["known_failure_detecting_tests"], "missing counterexample index")
    report = {
        "scope": "train only, fixed Qwen4 outputs, CPU runtime sandbox, no model calls",
        "inputs_sha256": {k: sha(p.read_bytes()) for k, p in FILES.items()},
        "runtime_sha256": {m.__name__: sha(Path(m.__file__).read_bytes()) for m in (ct, sandbox)},
        "alignment": {"q4_text": len(q4), "replay": len(replay), "boundary": len(old),
                      "archive": len(archive), "teacher_hashes_matched": len(new),
                      "finish_reason": Counter(j["reason"] for j in new.values())},
        "baseline": audit, "pools": pools, "teacher_filter_drops": drops,
        "dedup_boundary_plus_teacher": dedup,
        "archive_plus_teacher": merged,
        "known_failures": {
            "teacher_only": len(catches["teacher"] - catches["boundary"]),
            "boundary_only": len(catches["boundary"] - catches["teacher"]),
            "both": len(catches["teacher"] & catches["boundary"]),
            "union": len(catches["teacher"] | catches["boundary"]),
        },
        "notes": [
            "All pools are evaluated on the 364 shared IDs after excluding original training inputs.",
            "Boundary is the raw historical batch. Archive is the historical verified subset.",
            "Both pass requires both programs to pass all original training probes and the proposed assertion.",
            "Distinct AST does not establish semantic independence. Novelty is keyed by training ID and call input.",
            "Failure detection requires a runnable proposal failing training probes and a passing reference.",
            "A disagreement between two previously passing programs is unadjudicated.",
            "Dedup isolates batch merging under the same eligibility rules, not a historical score rerun.",
            "Index references are one-based JSONL rows and lines within the teacher tests field.",
        ],
    }
    (HERE / "teacher_code_index.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in selected), encoding="utf-8")
    (HERE / "teacher_code_stats.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
