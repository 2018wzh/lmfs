"""Read only the de-identified stdout of remote_review.py cast_scan.py.

Verify it against the frozen local atlas, then emit the five requested prose
fields. The transport data are never persisted. No serving imports.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "final7"
CURRENT = "z7ymbpick"
CONTROLS = ("z7rreference", "z7rdetail", "z7rconfirm", "z7rdebias")
TAGS = {name + "_" + s for name in (CURRENT, *CONTROLS) for s in ("a", "b")}


def load(name):
    return json.loads((ARCHIVE / name).read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_evidence():
    rows, meta = {}, {}
    for n in (1, 3):
        info = load(f"atlas{n}.json")
        file = ARCHIVE / f"atlas{n}.jsonl.gz"
        assert info["sha"] == sha(file)
        for tag, run in info["runs"].items():
            if tag in TAGS:
                meta[tag], rows[tag] = run, {}
        with gzip.open(file, "rt", encoding="utf8") as stream:
            for line in stream:
                if '"cast"' not in line:
                    continue
                r = json.loads(line)
                if r["run"] not in TAGS or r["kind"] != "cast":
                    continue
                t = r["run"]
                assert re.fullmatch("[0-9a-f]{12}", r["id"]) and r["id"] not in rows[t]
                rows[t][r["id"]] = r
    assert rows.keys() == TAGS
    ids = set(rows[CURRENT + "_a"])
    runs = load("roundnoon_runs.json")["runs"]
    assert len(ids) == 56 and all(set(v) == ids for v in rows.values())
    assert len({runs[t]["weight"] for t in TAGS}) == 1
    for t in TAGS:
        assert runs[t]["model"] == "mb" and meta[t]["seed"] == runs[t]["seed"] == (6101 if t.endswith("_a") else 6102)
        assert all(v["final"] in ("correct", "wrong") for v in rows[t].values())
        assert sum(v["final"] == "correct" for v in rows[t].values()) == runs[t]["subjects"]["cast"]["correct"]
    for arm in (CURRENT, *CONTROLS):
        assert all(rows[arm + "_a"][k]["final"] == rows[arm + "_b"][k]["final"] for k in ids)
    frozen = ARCHIVE / "v7finalnoon_runtime.zip"
    older = ARCHIVE / "roles77.zip"
    assert sha(frozen) == load("v7finalnoon_result.json")["runtime"]
    assert sha(older) == load("roles77.json")["zip"]
    with zipfile.ZipFile(frozen) as now, zipfile.ZipFile(older) as old:
        recipe = json.loads(now.read("runtime/candidate.json"))["settings"]
        assert all(meta[CURRENT + "_" + s]["settings"] == recipe for s in "ab")
        for name in ("cast_ensemble", "visual_recheck", "solvers"):
            rel = f"harness/{name}.py"
            a, b = now.read("runtime/" + rel), old.read(rel)
            if name == "solvers":
                a, b = (text.split(b"class CastSolver(")[1].split(b"class ObjectSolver(")[0] for text in (a, b))
            assert a == b
    return rows


def check_run(scan, atlas, tag, suffix):
    release = load("release_comparison.json")[tag]["by_kind"]["cast"]
    for i, r in atlas.items():
        x = scan[i][suffix]
        e = r["evidence"]
        assert all(scan[i][f] for f in ("equal_final", "equal_votes", "equal_probabilities"))
        assert scan[i]["a"]["tiles"] == scan[i]["b"]["tiles"]
        assert r["observed"] and not r["dropped"] and r["accepted"] and not r["changed"]
        assert r["last"] == "cast_verify_excluded_rerank" and r["first"] == "cast_ensemble_fast"
        assert r["fast"] == r["final"] == ("correct" if x["hit"] else "wrong")
        assert x["votes"] == e["agreement_3way"] and (x["distinct"] > 1) == e["disagreement"]
        assert x["stable"] == e["top2_stable"] and e["valid_orders"] == 3 and e["missing_orders"] == 0
        assert x["decision"] == e["verify_decision"]
        assert abs(x["gap"] - e["margin"]) < 1e-6 and abs(x["jsd"] - e["jsd"]) < 1e-6
        assert abs(x["total_ms"] - r["final_ms"]) < 0.07
        assert r["calls_total"] == 3 + x["valid_extra"] and not r["tokens_total"]
        views = [v for v in r["events"] if v["event"] == "visual_view"]
        assert x["view_ready"] == x["result_ok"] == len(views) == int(e["disagreement"])
        assert all(v["status"] == "prepared" and v["layout"] == "visible_tiles" for v in views)
        assert x["omit_same"] + x["omit_changed"] + x["omit_tied"] == 3
    assert release["count"] == len(atlas) == 56
    assert sum(v["final"] == "correct" for v in atlas.values()) == release["final_correct"] == 30
    assert sum(v["calls_total"] for v in atlas.values()) == release["requests"] == 195


def fmt(x):
    return f"{100 * x:.2f}"


def describe(x, seed):
    t, u = x["tiles"]
    vote = ("三序同选" if x["distinct"] == 1 else "三序各异" if x["distinct"] == 3
            else "2比1，取两票者" if x["votes"] == 2 else "2比1，均值取一票者")
    tie = "（其中一序首位并列）" if x["tied"] else ""
    assert x["tied"] in (0, 1)
    status = {"protected": "未追加", "unconfirmed": "两格横拼反序未确认",
              "confirmed": "两格横拼反序确认原选"}[x["decision"]]
    outcome = "命中" if x["hit"] else "未中"
    if seed == 6101:
        evidence = "前二集合稳定" if x["stable"] else "前二集合有变化"
    else:
        evidence = f"追加评分{int(x['extra_ms'])}毫秒" if x["valid_extra"] else "只用原图三序"
    return (f"{seed}，揭{t}、{u}格。{vote}{tie}，前二差{fmt(x['gap'])}个百分点。"
            f"{status}，{evidence}，总计{x['total_ms']:.0f}毫秒，{outcome}。")


def diagnosis(x, detail, expanded):
    wrong = not x["hit"]
    narrow = x["gap"] < .15
    first, second = x["tiles"]
    spread = f"单序前二差{fmt(x['gap_min'])}至{fmt(x['gap_max'])}个百分点"
    if x["distinct"] == 1:
        runner = "次选也固定" if x["stable"] else f"次选有{x['unique_seconds']}人"
        basis = f"{runner}，{spread}。"
        if wrong:
            cause = "同选窄差失分" if narrow else "同选大差失分"
            if x["tied"]:
                cause = "并列同选失分"
                text = "一序最高分并列，记录的全票含顺序裁决。主图放大也未命中。"
                test = "对最高分并列的排列保留并列集合，比较两种反向排位下的首选稳定性和净改对。"
            elif narrow:
                text = "首选一致阻止了追加，主图放大和放宽复核门槛也均未命中。"
                test = (f"分别只保留{first}格和{second}格，比较首选迁移与前二差，检查两格证据是否相互抵消。"
                        if x["stable"] else
                        f"用相同名单分别遮住{first}格与{second}格，检查哪个格会改变次选集合及首选。")
            else:
                text = "合并差距较大仍失分，删去任一序都不换人。放大主图也未命中。"
                test = (f"在训练侧用保留{first}、{second}格和全遮罩两组输入，检查视觉证据是否能改变排名。"
                        if x["stable"] else
                        f"在独立同类素材上固定{first}、{second}格，换同作干扰项，比较首选漂移和净命中。")
        elif not detail:
            cause = "放大易损命中"
            text = "当前两轮都命中，放大主图对照两轮均失分。"
            if not expanded:
                text += "放宽追加门槛也将原选改错。"
            test = "保留原三序一致时的选择，在复核消融中单列原对改错与新增调用。"
        elif narrow:
            cause = "同选窄差命中"
            text = "原选优势较窄，删去任一序仍领先，主图放大也命中。"
            test = "保留原选作对照，检验低差值追加是否带来净收益，并单列误改。"
        else:
            cause = "同选大差命中"
            text = "删去任一序仍选原人，放大主图也命中。"
            test = "保留三序结果。用同格不同排列作稳定性检查，记录误改与时延。"
    else:
        changes = f"去掉一序的三种组合中，{x['omit_same']}组仍严格支持原选"
        if x["omit_tied"]:
            changes += f"，{x['omit_tied']}组并列"
        if x["omit_changed"]:
            changes += f"，{x['omit_changed']}组改选"
        basis = f"{changes}。"
        if not wrong:
            cause = "分歧保留命中"
            text = "原选虽险胜但正确，反序没有确认。仅用横拼图作主图也命中。"
            test = "保留并列时的回退，复测分歧重排是否把原本正确的两票者换掉。"
        elif detail:
            cause = "横拼主图可救"
            text = (f"原选仅获{x['votes']}票。追加横拼反序未确认，历史横拼主图按原三序却两轮命中。")
            test = (f"固定{first}、{second}格与三次追加预算，改用横拼原三序，核对新均值能否重复救回。")
        elif x["decision"] == "confirmed":
            cause = "追加确认仍错"
            text = "横拼反序三票均严格支持原选，仍未命中。共享同两格的确认不能提供独立真值。"
            test = f"分别消融{first}格和{second}格，比较单格与双格首选，检查错误是否由一格主导。"
        elif x["distinct"] == 3:
            cause = "三序各异失分"
            text = f"均值赢家只在{x['top2_support']}序进入前二，且一序最高分并列。横拼主图仍未中。"
            test = "单列无多数、单序有并列的条件，在练习赛中对照免费增揭与直接提交的净分。"
        else:
            cause = "二比一未决失分"
            text = "原选在三序均进入前二，但横拼反序未确认，横拼主图也未中。"
            test = (f"固定{first}、{second}格，对比交换拼接方向前后的两票者与均值赢家，统计能否净救回。"
                    if x["stable"] else "保留原三序各自首选作为候选范围，用独立视觉输入复测并记录救回和误改。")
    return cause, basis + text, test


def build(scan):
    rows = independent_evidence()
    assert set(scan) == set(rows[CURRENT + "_a"]) and len(scan) == 56
    reserve = {k: v for k, v in json.loads((HERE / "reserve.json").read_bytes()).items() if v["k"] == "cast"}
    assert reserve.keys() == scan.keys()
    for s in "ab":
        t = CURRENT + "_" + s
        check_run(scan, rows[t], t, s)
    out, rescued = {}, Counter()
    for key in sorted(scan):
        obs = scan[key]
        a, b = obs["a"], obs["b"]
        assert all(a[k] == b[k] for k in a if k not in ("total_ms", "extra_ms"))
        detail = rows["z7rdetail_a"][key]["final"] == "correct"
        expanded = rows["z7rconfirm_a"][key]["final"] == "correct"
        if a["distinct"] == 1 and not a["hit"]:
            assert not detail and not expanded and a["omit_same"] == 3
        cause, notes, test = diagnosis(a, detail, expanded)
        audit = reserve[key]
        assert audit["same_final"] and audit["same_fast"] and audit["a"] == audit["b"]
        possible = set(audit["a"]["reserve"])
        assert possible <= {"leaders", "majority"}
        if not a["hit"]:
            if "majority" in possible:
                assert "leaders" in possible and audit["a"]["majority_change"]
                notes += "事后核对，严格多数票也可救回。"
                test = "分开复测两票优先与横拼原三序。两条路径在本题重合，不能重复计分。"
            elif "leaders" in possible:
                notes += "原三序有首选命中，均值未保留。"
                if a["distinct"] == 3:
                    test = "用三序首选并集做盲复核。遇到单序并列时保留并列项，比较净改对与时延。"
                elif not detail:
                    test = "复核三序首选并集。对照新增可见格能否区分候选，记录原对改错和额外揭格成本。"
            elif a["distinct"] != 1:
                notes += "原三序首选均未命中。"
            rescued.update(possible)
            rescued["detail"] += int(detail)
            rescued["intersection"] += int(detail and "leaders" in possible)
        out[key] = dict(cause=cause, a=describe(a, 6101), b=describe(b, 6102), diagnosis=notes, next=test)
    assert rescued == dict(leaders=4, majority=1, detail=3, intersection=2)
    print("groups", dict(Counter(x["cause"] for x in out.values())))
    for s in "ab":
        base = rows[CURRENT + "_" + s]
        triggered = {k for k in base if base[k]["evidence"]["disagreement"]}
        total = 0
        for control in CONTROLS:
            other = rows[control + "_" + s]
            gain = {k for k in base if base[k]["final"] == "wrong" and other[k]["final"] == "correct"}
            loss = {k for k in base if base[k]["final"] == "correct" and other[k]["final"] == "wrong"}
            print(s, control, "overall gain/loss", len(gain), len(loss), "triggered", len(gain & triggered), len(loss & triggered))
            if control == "z7rdetail":
                assert len(triggered) == 9 and len(gain & triggered) == 3 and not loss & triggered
                assert all(other[k]["evidence"]["verify_decision"] in ("protected", "unconfirmed")
                           and not other[k]["changed"] for k in triggered)
                assert sorted(Counter(base[k]["bank"] for k in gain & triggered).values()) == [1, 2]
                total = sum((other if k in triggered else base)[k]["final"] == "correct" for k in base)
        assert total == 33
        costs = [v[s]["extra_ms"] for v in scan.values() if v[s]["valid_extra"]]
        print(s, "extra confirmation ms", min(costs), statistics.median(costs), max(costs))
    return json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks require assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    data = build(json.load(sys.stdin)).encode("utf8")
    dest = HERE / "cast.json"
    if not p.parse_args().check:
        dest.write_bytes(data)
    assert dest.read_bytes() == data
    print("verified", len(json.loads(data)), "anonymized CAST records", hashlib.sha256(data).hexdigest())
