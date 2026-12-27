"""Local diagnostics for research options. Never loads a model or invokes a judge.

The shape detector looks only at RGB pixels. Bank access is strictly Dev-only.
B2 is a known development fixture. Do not interpret cast replays as deployment scores.
"""

import json, hashlib, sys
import re
from collections import Counter, defaultdict
from itertools import permutations, combinations
from zipfile import ZipFile
from pathlib import Path
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V5 = ROOT / "v5"
RUNTIME = V5 / "evidence/candidate_v5_B4E2"
sys.path.insert(0, str(ROOT))
import numpy as np
from io import BytesIO
from PIL import Image
from contracts.build_split_manifest import source_paths, read_cards
import base64


def read(p):
    return json.loads(p.read_text("utf8"))


def metrics(rows):
    positions = [[r.index(i) for r in rows] for i in range(9)]
    neighbors = {tuple(sorted(x)) for r in rows for x in zip(r, r[1:])}
    flipped = sum(len({r.index(i) < r.index(j) for r in rows}) == 2 for i, j in combinations(range(9), 2))
    return dict(
        orders=["".join(str(x + 1) for x in r) for r in rows],
        adjacency=len(neighbors),
        both_directions=flipped,
        position_sum_1based=[sum(s) + 3 for s in positions],
    )


def permutation_test():
    assert "DEFAULT_SHIFTS: tuple[int, ...] = (0, 3, 6)" in (
        RUNTIME / "harness/cast_ensemble.py"
    ).read_text("utf8")
    base = list(range(9))
    default = [base[s:] + base[:s] for s in [0, 3, 6]]

    # Positions of identity i. Demand one of each third, one of each offset per third.
    def possible():
        for p in permutations(base):
            if any(i // 3 == j // 3 or i % 3 == j % 3 for i, j in enumerate(p)):
                continue
            q = [12 - i - j for i, j in enumerate(p)]
            if set(q) != set(base):
                continue
            m = metrics([base, [p.index(i) for i in base], [q.index(i) for i in base]])
            yield m

    best = max(possible(), key=lambda x: (x["both_directions"], x["adjacency"], x["orders"]))
    return dict(default=metrics(default), proposal=best)


def cast():
    runs = []
    for when in ["005557", "021907"]:
        d = read(V5 / f"evidence/live/run-20261224-{when}/cast_controls.json")
        assert d["split"] == "dev" and not d["calib_requests"] and not d["locked_holdout_requests"]
        assert not d["t_star_refit"] and d["inherited_t_star"] == 2.394996992501495
        runs.append(sorted(d["per_question"], key=lambda r: r["id"]))
    assert all(len(r) == 56 for r in runs)

    def index(rows):
        return [(r["id"], r["target_index"], r["visible_tiles"]) for r in rows]

    assert index(runs[0]) == index(runs[1])
    scores = np.array([[r["original"]["logprobs"] for r in rows] for rows in runs])
    gold = np.array([r["target_index"] for r in runs[0]])
    predicted = scores.argmax(2)
    recorded = np.array([[ord(r["original"]["letter"]) - 65 for r in rows] for rows in runs])
    assert np.array_equal(recorded, predicted)
    assert np.array_equal(
        gold == predicted, np.array([[r["original"]["grade"] == "correct" for r in rows] for rows in runs])
    )

    def softmax(x):
        e = np.exp(x / d["inherited_t_star"])
        return e / e.sum(axis=-1, keepdims=True)

    def delta(guess):
        ok = guess == gold
        base = predicted[1] == gold
        return dict(correct=int(ok.sum()), gained=int((ok & ~base).sum()), lost=int((~ok & base).sum()))

    return dict(
        A3=delta(predicted[0]),
        B4E2=delta(predicted[1]),
        same_pick=int((predicted[0] == predicted[1]).sum()),
        union=int((gold == predicted).any(0).sum()),
        logprob_mean=delta(scores.mean(0).argmax(1)),
        prob_mean=delta(softmax(scores).mean(0).argmax(1)),
    )


def token_probe():
    tk = Tokenizer.from_file(str(RUNTIME / "model/tokenizer.json"))
    sets = defaultdict(set)
    for l in (V5 / "s2/train.jsonl").read_text("utf8").splitlines():
        r = json.loads(l)
        k, t = r["kind"], r["target"].strip()
        if k in ("picture", "poem", "riddle") and len(t) >= 2 and "\u4e00" <= t[0] <= "\u9fff":
            sets[k].add(t)
    results = {}
    for k, targets in sets.items():
        c = Counter()
        for t in targets:
            first = tk.decode(tk.encode(t, add_special_tokens=False).ids[:1])
            c["one_hanzi" if first == t[0] else "merged" if first.startswith(t[0]) else "fragment"] += 1
        results[k] = dict(distinct=len(targets), **c)
    return results


def axis_lines(im, axis):
    edge = (np.abs(np.diff(im, axis=axis)).max(2) > 24).mean(axis=1 - axis)
    points = np.flatnonzero(edge > 0.18)
    if not len(points):
        return []
    return [round(g.mean() + 0.5) for g in np.split(points, np.flatnonzero(np.diff(points) > 6) + 1)]


def lattice(points):
    best = []
    for i, x in enumerate(points):
        for y in points[i + 1 :]:
            pitch = y - x
            if pitch < 12:
                continue
            group = [x, y]
            for z in points:
                if z <= y:
                    continue
                if abs(z - x - len(group) * pitch) <= max(4, pitch * 0.08):
                    group.append(z)
                    pitch = (z - x) / (len(group) - 1)
            if len(group) > len(best):
                best = group
    return best


def parse_grid(blob):
    with Image.open(BytesIO(blob)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
    xs, ys = [lattice(axis_lines(rgb, a)) for a in (1, 0)]
    if min(len(xs), len(ys)) < 5:
        return None
    dx, dy = np.median(np.diff(xs)), np.median(np.diff(ys))
    if abs(dx - dy) > max(dx, dy) * 0.08:
        return None
    cells = []
    for a, b in zip(ys, ys[1:]):
        line = []
        for c, d in zip(xs, xs[1:]):
            interior = rgb[a + (b - a) // 4 : b - (b - a) // 4, c + (d - c) // 4 : d - (d - c) // 4]
            ratios = np.ptp(interior, axis=2) > 48
            ratio = ratios.mean()
            if 0.1 < ratio < 0.9:
                return None
            line.append(int(ratio >= 0.9))
        cells.append(line)
    if len({v for r in cells for v in r}) < 2:
        return None
    return cells


def poem_shape(prompt):
    result = []
    for line in prompt.splitlines():
        if not any(c in line for c in "，。！？；"):
            continue
        if "请按原序" in line or "只输出" in line or "《诗经》" in line:
            continue
        s = re.sub(r"\s+", "", line)
        if re.fullmatch(r"[\u3400-\u9fff_＿，。！？；、：]+", s):
            result.append(s)
    return result


def copy_probe(lines, target=None):
    # Nearest other stanza with identical punctuation/character positions.
    layout = [re.sub(r"[\u3400-\u9fff_＿]", "x", s) for s in lines]
    stats = Counter()
    it = iter(target) if target is not None else None
    for i, line in enumerate(lines):
        near = sorted(
            (j for j in range(len(lines)) if i != j and layout[j] == layout[i]),
            key=lambda j: (abs(i - j), j),
        )
        for k, c in enumerate(line):
            if c not in "＿_":
                continue
            stats["blanks"] += 1
            correct = next(it) if it is not None else None
            options = [lines[j][k] for j in near if lines[j][k] not in "＿_"]
            if options:
                stats["supported"] += 1
                if it is not None and options[0] == correct:
                    stats["match"] += 1
                if len(options) >= 2 and len(set(options)) == 1:
                    stats["unanimous"] += 1
                    if it is not None and options[0] == correct:
                        stats["unanimous_match"] += 1
    stats["examples"] = 1
    if stats["supported"]:
        stats["has_anchor"] = 1
    if it is not None and stats["blanks"] == stats["supported"] == stats["match"]:
        stats["all_match"] = 1
    return stats


def poem_train():
    total = Counter()
    groups = set()
    for line in (V5 / "evidence/b4/train.jsonl").read_text("utf8").splitlines():
        r = json.loads(line)
        if r["kind"] != "poem" or r["meta"]["source"] != "shijing305":
            continue
        lines = poem_shape(r["prompt"])
        if len(r["target"]) != sum(c in "＿_" for l in lines for c in l) or not r["target"]:
            continue
        total.update(copy_probe(lines, r["target"]))
        groups.add(r["meta"]["group_id"])
    return dict(total, groups=len(groups))


def dev_coverage(manifest_file):
    meta = json.loads(manifest_file.read_text("utf8"))
    root = source_paths()[0]
    dev = meta["splits"]["dev"]
    assert len(set(dev)) == len(dev) == 28 and set(dev).isdisjoint(
        meta["splits"]["calib"] + meta["splits"]["locked_holdout"]
    )
    images = checked = accepted = 0
    poems = Counter()
    for bank in dev:
        cards = read_cards(root / bank / "cards.json", meta["bank_sha256"][bank])
        for card in cards:
            if card["kind"] == "poem":
                poems.update(copy_probe(poem_shape(card["prompt"])))
            if card["kind"] != "math":
                continue
            checked += 1
            if not card.get("image"):
                continue
            images += 1
            g = parse_grid(base64.b64decode(card["image"].split(",", 1)[-1]))
            accepted += g is not None
    assert checked == 56
    assert poems["examples"] == 56
    return dict(
        math=dict(checked=checked, with_image=images, recognized_shapes=accepted), poem_input_only=poems
    )


def b2_grid(path):
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "aa09d42bcff647430f95cdbcbab8146ede6d2cb08adb568fe0e1373ef71a6cbe"
    )
    exact = total = cell_count = 0
    with ZipFile(path) as z:
        for l in z.read("items.jsonl").decode("utf-8-sig").splitlines():
            row = json.loads(l)
            if row["kind"] != "math":
                continue
            for d in [dict(row["meta"], image=row["image"]), row["meta"]["variant"]]:
                guess = parse_grid(z.read(d["image"]))
                total += 1
                exact += guess == d["grid"]
                cell_count += sum(map(len, d["grid"]))
    return dict(n=total, exact=exact, cells=cell_count)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Requires assertions")
    result = dict(
        orders=permutation_test(),
        cast=cast(),
        first_token=token_probe(),
        b2=b2_grid(Path(sys.argv[1])),
        poem_training=poem_train(),
        dev=dev_coverage(ROOT / "contracts/split_manifest.json"),
    )
    print(json.dumps(result, ensure_ascii=False))
    (HERE / "frontier.json").write_text(json.dumps(result, indent=2) + "\n", "utf8")
