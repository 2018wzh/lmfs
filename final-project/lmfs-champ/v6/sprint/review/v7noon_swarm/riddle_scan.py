"""Read-only snippet for remote_review.py. Emit equality flags and counts only."""
from zipfile import ZipFile

# SHA-256 of the previous Dev details as pinned by final7/atlas1.json.
previous = []
for tag, expected in (
    ("mb_tuning2", "b2d595469ae9081994c0113ee97037d2e3dfb6cfd3d402e5bde0cbbdff14dc3f"),
    ("mb_tuning", "fa9113f69909dd3e50f7f212fa7c56a3d4ef9b51498455728f1141f0cc956f03"),
):
    report = json.loads((Path(tag) / "report.json").read_bytes())["summary"]
    assert report["snapshot"] == "local_bank_sha256" and report["total"] == 448
    assert report["calib_requests"] == report["locked_holdout_requests"] == 0
    data = (Path(tag) / "dev28/dev_v41_details.jsonl").read_bytes()
    assert sha256(data).hexdigest() == expected
    previous.append({ident(x["id"]): x for x in map(json.loads, data.splitlines())
                     if x["kind"] == "riddle"})


def short_outputs(row):
    # The writer may label the native continuation as another repair.
    native = {s["continuation"] for s in ev(row, "native_segment")}
    pair = [r for r in row["requests"] if r["stage"] in ("fast", "repair")
            and r.get("request_id") not in native]
    assert [q["stage"] for q in pair] == ["fast", "repair"]
    return tuple(q["text"] for q in pair)


def measure(row, old):
    # No text, token arrays, prompts or reference fields leave this process.
    first, alt = short_outputs(row)
    meta = row["diagnostics"]["verify"]["meta"]
    decision = meta["verify_decision"]
    assert decision in {"swap_agree", "keep_fast"}
    assert row["fast_grade"] in {"correct", "review"} and row["final_grade"] in {"correct", "review"}
    assert row["fast"] == first.strip()
    assert row["final"] == (alt if decision == "swap_agree" else first).strip()
    assert (first != alt) == meta["conflict"]
    assert len(ev(row, "native_segment")) == int(meta["conflict"])
    assert not ev(row, "native_decision")
    out = dict(equal=first == alt, original=short_outputs(old) == (first, alt),
               same_final_old=old["final"] == row["final"], changed=decision == "swap_agree",
               scored=row["final_grade"] == "correct", first_scored=row["fast_grade"] == "correct",
               calls=len(row["requests"]), slots=len(meta["origins"]))
    if meta["conflict"]:
        assert len([r for r in row["requests"] if r["stage"] == "score"]) == 2
        seg, = ev(row, "native_segment")
        q, = [r for r in row["requests"] if r.get("request_id") == seg["continuation"]]
        tokens = q["token_ids"]
        out.update(native_n=len(tokens), cap=q["max_tokens"], cap_hit=q["finish_reason"] == "length",
                   end_markers=tokens.count(248069), extra_starts=tokens.count(248068),
                   no_close=seg["state"] == "no_unique_close", margin=round(meta["margin"], 5))
    return out


def public_checks(prompt, value):
    # Generic form and relation checks, no export of individual characters.
    value = value.strip()
    form = "phrase"
    if re.fullmatch(r"\d{1,2}[:：]\d{2}", value):
        form = "clock"
    elif re.fullmatch(r"\d+月\d+日", value):
        form = "calendar"
    elif re.fullmatch(r"第[\d一二三四五六七八九十]+", value):
        form = "ordinal"
    elif value.isnumeric():
        form = "numeral"
    elif re.fullmatch(r"\d+[\u3400-\u9fff]+", value):
        form = "quantity"
    elif re.fullmatch(r"\d+(?:[、，,]\d+)+", value):
        form = "list"
    tests = dict(form=form, appears=value in prompt, reverse_appears=value[::-1] in prompt,
                 sequence_rule=bool(re.search("从小到大|升序", prompt)))
    if tests["sequence_rule"] and form == "list":
        numbers = [int(n) for n in re.findall(r"\d+", value)]
        tests["ascending"] = numbers == sorted(numbers)
    return tests


items = pairs("riddle")
assert len(items) == 56 and all(set(v) == {u for u, _, _ in items} for v in previous)
out = {}
with ZipFile("../gen2_dev_only.zip") as archive:
    for uid, left, right in items:
        assert re.fullmatch("[0-9a-f]{12}", uid) and left["id"] == right["id"]
        _, bank, index = left["id"].split("-")
        prompt = json.loads(archive.read(f"dev/{bank}/cards.json"))[int(index) - 1]["prompt"]
        assert prompt and left["kind"] == right["kind"] == "riddle"
        out[uid] = dict(a=measure(left, previous[0][uid]), b=measure(right, previous[1][uid]),
                        same_pair=short_outputs(left) == short_outputs(right),
                        same_final=left["final"] == right["final"],
                        forms=[public_checks(prompt, v) for v in short_outputs(left)])
print(json.dumps(out, separators=(",", ":"), sort_keys=True, allow_nan=False))
