"""Build or re-verify a local training-only two-view distillation pilot."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys
import tarfile

from PIL import Image
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
V6 = HERE.parents[1]
SRC = V6 / "contrast_aot"
OUT = HERE / "pilot"
sys.path.insert(0, str(V6))
from train_gate import Checks, pp, sha, vd

ORDERS = ("123456789", "974812635")
LETTERS = "ABCDEFGHI"
TEACHER = "qwen4-35b-a3b"
INPUTS = {
    "contrast_aot/metadata.json": "f9db3411fa19f9548de9a0b0e9a0eebea17305a532bbdfc0bf8738357f7a0484",
    "contrast_aot/rollouts.jsonl": "d1c474b9bf03c4daa25b06df9e449b88be271f8fcff9e3166c6c8eadab2628d8",
    "contrast_aot/second_view.jsonl": "f7bd3871d1ce547cfc15f7ad67aa098de6e2527be1c4a4b2ad0055f940045888",
    "role_prompt.tgz": "6e00a7810edd518f135262db3f40c525cd2d3f41b76584afe60c606b65fe1521",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def line(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


class TokenIds:
    """Adapt tokenizers.Encoding to the token ID list used by the training contract."""
    def __init__(self, file):
        self.tokenizer = Tokenizer.from_file(str(file))

    def encode(self, text, *, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


def source_data():
    if not __debug__:
        raise RuntimeError("run without -O so the training gates are active")
    assert all(sha(V6 / path) == value for path, value in INPUTS.items())
    metadata = json.loads((SRC / "metadata.json").read_text("utf8"))
    ref = {r["id"]: r for r in metadata}
    assert len(ref) == len(metadata) == len({r["source_sha256"] for r in metadata}) == 110
    assert all(r["split"] == "train" and r["source"] == "10.17632/fzrj2xc9rt.2" for r in metadata)
    with tarfile.open(V6 / "role_prompt.tgz", "r:gz") as archive:
        jobs = json.loads(archive.extractfile("requests.json").read())
        assert len(jobs) == len(ref) and {j["id"] for j in jobs} == set(ref)
        for job in jobs:
            r = ref[job["id"]]
            names, file = r["candidates"], r["id"] + ".png"
            assert job["file"] == file and job["first"] == r["first"]
            assert len(set(names)) == len(names) == 9 and r["name"] in names
            assert archive.extractfile(file).read() == (SRC / file).read_bytes()
            r["menus"] = [job["prompt"], job["shifted"]]
            for order, prompt in zip(ORDERS, r["menus"]):
                assert pp.parse_cast_candidates(prompt) == [names[int(i) - 1] for i in order]
    table = {}
    for index, file in enumerate(("rollouts.jsonl", "second_view.jsonl")):
        rows = (SRC / file).read_text("utf8").splitlines()
        assert len(rows) == (2420, 1980)[index]
        for lineno, text in enumerate(rows, 1):
            row = json.loads(text)
            k, tiles, j = row["id"], row["tiles"], row["shift"]
            assert k in ref and j in (0, 1) and not row.get("error")
            first = (ref[k]["first"] - 1 + 4 * index) % 9 + 1
            if tiles not in ("", ORDERS[0]):
                assert tiles[0] == str(first) and len(set(tiles)) == len(tiles)
            key = k, tiles, j
            assert key not in table
            table[key] = dict(row, source=file, line=lineno)
    assert len(table) == 4400
    return ref, table


def canonical(row):
    """Softmax over exactly the recorded A-I support at T=1, then undo menu order."""
    lp, order = row["lp"], ORDERS[row["shift"]]
    if set(lp) != set(LETTERS) or not all(math.isfinite(x) and x <= 0 for x in lp.values()):
        return None
    mass = sum(math.exp(x) for x in lp.values())
    if not 0 < mass <= 1.00001:
        return None
    p = [math.exp(lp[LETTERS[order.index(i)]]) / mass for i in ORDERS[0]]
    label = row["answer"].strip().strip("。. ")
    decoded = int(order[LETTERS.index(label)]) - 1 if label in list(LETTERS) else -1
    return p, decoded, mass


def classify(pair, blank, y):
    if None in pair or None in blank:
        return "incomplete"
    if not all(p[y] == max(p) and p.count(p[y]) == 1 for p, _, _ in pair):
        return "not_both_strict_gold"
    if not all(decoded == y for _, decoded, _ in pair):
        return "decoded_mismatch"
    if any(p[y] >= max(p) or decoded in (-1, y) for p, decoded, _ in blank):
        return "blank_hit_or_invalid"
    if not all(a[0][y] > b[0][y] for a, b in zip(pair, blank)):
        return "no_visual_gain"
    return "eligible"


def entropy(probs):
    return -sum(p * math.log2(p) for p in probs if p > 0)


def select(ref, table):
    ledger, selected = [], []
    for k, r in sorted(ref.items()):
        y = r["candidates"].index(r["name"])
        blank = [canonical(table[k, "", j]) for j in (0, 1)]
        seen, pool = {}, []
        for view in (0, 1):
            start = (r["first"] - 1 + 4 * view) % 9 + 1
            for other in range(1, 10):
                if other == start:
                    continue
                tiles = f"{start}{other}"
                mask = "".join(sorted(tiles))
                rows = [table[k, tiles, j] for j in (0, 1)]
                pair = [canonical(row) for row in rows]
                tag = classify(pair, blank, y)
                if mask in seen:
                    assert seen[mask] == pair
                    tag = "duplicate_mask"
                seen[mask] = pair
                audit = dict(origin_id=k, view=view, tiles=tiles, first_line=rows[0]["line"],
                             second_line=rows[1]["line"], decision=tag)
                ledger.append(audit)
                if tag == "eligible":
                    key = digest(f"softcast-v1:{k}:{mask}".encode())
                    pool.append((key, audit, pair))
        assert len(seen) == 15
        if not pool:
            continue
        _, audit, pair = min(pool, key=lambda x: x[0])
        audit["decision"] = "selected"
        q = [(a + b) / 2 for a, b in zip(pair[0][0], pair[1][0])]
        assert abs(sum(q) - 1) < 1e-10 and q[y] == max(q)
        info = dict(model=TEACHER, temperature=1.0, labels=LETTERS,
                    source=("rollouts", "second_view")[audit["view"]],
                    log_lines=[audit["first_line"], audit["second_line"]],
                    blank_lines=[table[k, "", j]["line"] for j in (0, 1)],
                    candidate_mass=[v[2] for v in pair], p_gold=[v[0][y] for v in pair],
                    blank_p_gold=[v[0][y] for v in blank], mean_p_gold=q[y],
                    entropy_bits=entropy(q), js_bits=max(0, entropy(q) - sum(entropy(v[0]) for v in pair) / 2))
        selected.append((r, audit, q, info))
    return ledger, selected


def masked_input(r, tiles, gate):
    """Reproduce teacher_role.py's two visible 128px cells for the training loader."""
    original = (SRC / (r["id"] + ".png")).read_bytes()
    assert not {r["source_sha256"], digest(original), vd.pixel_hash(original)} & gate.im
    with Image.open(io.BytesIO(original)) as img:
        assert img.size == (384, 384) and img.mode == "RGB"
        x = Image.new("RGB", img.size, pp.CAST_MASK_RGB)
        for tile in tiles:
            row, col = divmod(tile - 1, 3)
            box = col * 128, row * 128, (col + 1) * 128, (row + 1) * 128
            x.paste(img.crop(box), box)
    buf = io.BytesIO()
    x.save(buf, format="PNG")
    return buf.getvalue()


def build(write=False):
    ref, table = source_data()
    ledger, selected = select(ref, table)
    gate = Checks()
    tok_file = V6.parent / "v5/evidence/candidate_v5_B4E2/model/tokenizer.json"
    tok = TokenIds(tok_file)
    if write:
        OUT.mkdir(exist_ok=False)
        (OUT / "images").mkdir()
    files = {}

    def emit(name, raw):
        path = OUT / name
        if write:
            with path.open("xb") as f:
                f.write(raw)
        if path.read_bytes() != raw:
            raise ValueError(f"reproduction mismatch in {name}")
        files[name] = digest(raw)

    records = []
    image_hashes = set()
    for r, audit, q, info in selected:
        k, tiles = r["id"], list(map(int, audit["tiles"]))
        pic = masked_input(r, tiles, gate)
        pixel_hash = vd.pixel_hash(pic)
        assert pixel_hash not in image_hashes
        image_hashes.add(pixel_hash)
        rel = f"images/{k}_{audit['tiles']}.png"
        emit(rel, pic)
        for j, order in enumerate(ORDERS):
            prompt = r["menus"][j]
            names = pp.parse_cast_candidates(prompt)
            p = [q[int(i) - 1] for i in order]
            assert p == [q[r["candidates"].index(name)] for name in names]
            target = LETTERS[names.index(r["name"])]
            assert p[LETTERS.index(target)] == max(p)
            pp.assert_label_boundary(tok, "<|vision_start|><|image_pad|><|vision_end|>\n" + prompt,
                                     pp.CAST_LABELS, pp.QWEN35_TOKEN_IDS["cast"])
            row = dict(id=f"softcast_{k}_{audit['tiles']}_{j}", kind="cast", prefix="[CAST]",
                       image=rel, prompt=prompt, target=target,
                       meta=dict(split="train", origin_id=k, group_id=r["group_id"], source=r["source"],
                                 source_image_hash=r["source_sha256"], image_sha256=digest(pic),
                                 visible_tiles=tiles, franchise="AOT",
                                 teacher=dict(info, menu_order=order, probs=p)))
            if not gate.admit(row, OUT):
                raise ValueError("train_gate rejected a proposed training record")
            records.append(row)
    counts = Counter(item["decision"] for item in ledger)
    assert len(ledger) == 1760 and len(records) == 2 * counts["selected"]
    emit("train.jsonl", "".join(map(line, records)).encode())
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(ledger[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(ledger)
    emit("selection.csv", stream.getvalue().encode())
    quality = {}
    for field in ("mean_p_gold", "entropy_bits", "js_bits"):
        values = [info[field] for _, _, _, info in selected]
        quality[field] = dict(low=min(values), median=statistics.median(values),
                              mean=statistics.mean(values), high=max(values))
    stats = dict(input_frames=len(ref), input_works=1, observations=len(ledger), filters=counts,
                 unique_complete_masks=len(ledger) - counts["duplicate_mask"] - counts["incomplete"],
                 accepted_masks_before_cap=counts["eligible"] + counts["selected"],
                 distinct_frames=len(selected), train_rows=len(records), gate_passes=len(records),
                 selected_by_log=Counter(info["source"] for *_, info in selected),
                 frames_per_class=sorted(Counter(r["group_id"] for r, *_ in selected).values()),
                 target_counts=Counter(r["target"] for r in records), quality=quality,
                 status="diagnostic_only", scale_up=False,
                 reason="Single work, teacher-correct subset, repeated menus, sparse classes.")
    manifest = dict(schema=1, scope="local noncommercial train only", inputs=INPUTS,
                    tokenizer_sha256=sha(tok_file), teacher=TEACHER, orders=ORDERS, temperature=1.0,
                    train_gate_sha256=sha(V6 / "train_gate.py"), stats=stats, files=files.copy())
    emit("manifest.json", json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    actual = {p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file()}
    assert actual == set(files)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="create a new pilot directory, never overwrite")
    args = parser.parse_args()
    print(line(build(args.build)), end="")
