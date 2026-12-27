"""Read-only via remote_review.py. Emit anonymous status codes and counts only."""
import zipfile

items = pairs("picture")
assert len(items) == 56
archive = Path("mb_tuning2/dev28/dev_v41_details.jsonl").read_bytes()
assert sha256(archive).hexdigest() == "b2d595469ae9081994c0113ee97037d2e3dfb6cfd3d402e5bde0cbbdff14dc3f"
prior = {ident(q["id"]): q for q in map(json.loads,archive.splitlines()) if q["kind"] == "picture"}
assert set(prior) == {i for i,_,_ in items}


def category(q):
    if "歇后语" in q:
        return "continuation"
    if any(x in q for x in ("姓名", "人名", "名字")):
        return "person"
    if "城市" in q or "地名" in q:
        return "place"
    if "四字词语" in q:
        return "phrase"
    assert "成语" in q
    return "idiom4" if explicit(q) else "idiom"


def explicit(q):
    match = re.search(r"([四三两二])(?:个汉?)?字", q)
    return {"四":4,"三":3,"两":2,"二":2}[match[1]] if match else None


def prompt_style(q):
    if "典故" in q:
        return "allusion"
    if "谐音" in q:
        return "phonetic"
    if any(t in q for t in ("形容", "表示", "比喻")):
        return "gloss"
    if "符号" in q:
        return "symbol"
    return "other"


def directional(s):
    # Surface-level directional language only. No inferred answers.
    return ("counter" if re.search("[逆反违背抗]",s) else
            "aligned" if re.search("[顺随同]",s) else "unspecified")


def compare(x, y):
    return {"overlap":sum((Counter(x)&Counter(y)).values()),
            "permutation":x!=y and Counter(x)==Counter(y),
            "eq":x==y}


def read_item(row, old, q):
    req = row["requests"]
    seg, = ev(row, "native_segment")
    act, = ev(row, "native_action")
    resume, = ev(row, "native_resume")
    assert req[2]["request_id"] == seg["preview"] and req[3]["request_id"] == seg["continuation"]
    assert seg["forwarded"] and act["prefix_preserved"] and act["images"] == 2
    assert resume["continued"] and resume["template_open"] and resume["image_count"] == 2
    assert all(r["finish_reason"] == "stop" for r in req[:2])
    short, alternate = [r["text"] for r in req[:2]]
    assert all(re.fullmatch(r"[\u3400-\u9fff]+",s) for s in (short,alternate))
    assert row["fast"] == short
    assert row["final_grade"] in ("correct","review") and row["fast_grade"] in ("correct","review")
    meta = row["diagnostics"]["verify"]["meta"]
    assert meta["verify_decision"] in ("same","replace","keep")
    margins = [round(x["margin"],5) for x in meta["attempts"]]
    ids = req[3]["token_ids"]
    # Count protocol delimiters only. Never decode or inspect internal reasoning.
    out = dict(short_len=len(short), alt_len=len(alternate), final_len=len(row["final"]),
               pair=compare(short,alternate), selected_alt=row["final"]==alternate,
               matches_old=[short==old["requests"][0]["text"],alternate==old["requests"][1]["text"],
                            row["final"]==old["final"]],
               grade=row["final_grade"], first_grade=row["fast_grade"],
               prompt_echo=row["final"] in q, chars_in_prompt=sum((Counter(row["final"])&Counter(q)).values()),
               closes=ids.count(248069),opens=ids.count(248068), native_tokens=len(ids),
               open_pos=ids.index(248068) if 248068 in ids else None,
               close_pos=ids.index(248069) if 248069 in ids else None,
               margins=margins, status=meta["verify_decision"], total=len(req),
               tokens=sum(len(r.get("token_ids",[])) for r in req))
    if "方向" in q:
        out["directions"] = [directional(short),directional(alternate)]
    if seg["state"]=="closed":
        assert out["opens"]==0 and out["closes"]==1
        assert ids.index(248069)==seg["thought_tokens"] and len(ids)-1-ids.index(248069)==seg["answer_tokens"]
        native = req[3]["text"].rpartition("</think>")[2].strip().strip('「」“”《》"。')
        if native:
            out["visible"] = {"n":len(native), "vs_fast":compare(short,native),
                              "vs_alt":compare(alternate,native), "echo":native in q, "chosen":row["final"]==native}
            if "directions" in out:
                out["directions"].append(directional(native))
    return out


data={}
with zipfile.ZipFile("../gen2_dev_only.zip") as z:
    for i, x, y in items:
        assert x["id"]==y["id"] and x["kind"]==y["kind"]=="picture"
        _, bank, index = x["id"].split("-")
        prompt = json.loads(z.read(f"dev/{bank}/cards.json"))[int(index)-1]["prompt"]
        data[i] = dict(category=category(prompt), required=explicit(prompt), style=prompt_style(prompt),
                       a=read_item(x,prior[i],prompt), b=read_item(y,prior[i],prompt),
                       same_final=x["final"]==y["final"],
                       same_view=ev(x,"native_segment")[0]["view_sha"]==ev(y,"native_segment")[0]["view_sha"])
print(json.dumps(data,ensure_ascii=True,separators=(",",":")))
