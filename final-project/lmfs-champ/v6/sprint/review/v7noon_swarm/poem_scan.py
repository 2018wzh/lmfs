"""Remote-only snippet for remote_review.py. All output consists of numbers and closed categories."""
from difflib import SequenceMatcher
import zipfile

ALLOWED = ("direct", "forward2", "anchor0", "anchor1", "name0", "name1", "title0", "title1")


def han(s):
    return "".join(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002a6df]", s))


def clean(s):
    s = s.rsplit("</think>", 1)[-1].strip()
    return "" if "<think>" in s else re.sub(r"^答案[：:]\s*", "", s).strip()


def common(x, y):
    return SequenceMatcher(None, x, y, autojunk=False).find_longest_match().size


def parse(prompt):
    lines = [s.strip() for s in prompt.splitlines() if s.strip() not in ("", "[POEM]", "答案：")]
    lines = [s for s in lines if not s.startswith("《诗经》") and "请按原序" not in s and "只输出诗文" not in s] or lines
    body = "\n".join(lines)
    mask = "".join("_" if c in "_＿" else c for c in body if c in "_＿" or han(c))
    n, visible = mask.count("_"), mask.strip("_")
    pre = mask.startswith("_")
    assert n > 0 and len(visible) >= 4 and mask in ("_" * n + visible, visible + "_" * n)
    return body, n, visible, pre


def extract_requests(row, n):
    cap = min(512, max(24, 3 * n))
    assert cap not in (36, 320, 340)
    sent = {x["request"]: x for x in ev(row, "dispatch")}
    recv = {x["request"]: x for x in ev(row, "response")}
    gen = sorted((x for x in row["requests"] if "token_ids" in x),
                 key=lambda x: sent[x["request_id"]]["order"])
    assert len(sent) == len(recv) == len(gen)
    calls, text, prompt_digests = {}, {}, {}
    count = Counter()
    for x in gen:
        rid = x["request_id"]
        assert recv[rid]["response_sha"] == sha256(x["text"].encode()).hexdigest()
        if x["stage"] == "fast":
            key = "direct"
        else:
            assert x["stage"] == "branch"
            family = {320: "anchor", 36: "name", 340: "title", cap: "forward"}[x["max_tokens"]]
            key = family + str(count[family] if family != "forward" else 2)
            count[family] += 1
        assert key in ALLOWED and key not in calls
        text[key] = clean(x["text"])
        prompt_digests[key] = sent[rid]["prompt_sha"]
        calls[key] = len(x["token_ids"])
    return calls, text, prompt_digests


def assess(text, visible, n, pre, cue):
    width = n + len(visible)
    best, offsets, fills = None, [], set()
    for j in range(len(text) - width + 1):
        block = text[j:j+width]
        v, f = (block[n:], block[:n]) if pre else (block[:-n], block[-n:])
        diff = sum(a != b for a, b in zip(v, visible))
        best = diff if best is None else min(best, diff)
        if diff == 0:
            offsets.append(j)
            fills.add(f)
    cat = ("fit" if len(fills) == 1 else "amb" if fills else "boundary" if visible in text
           else "short" if best is None else "near" if best == 1 else "off")
    return fills, [cat, len(text), common(visible, text), best, int(cue in text), len(offsets)]


def analyze(row, basis):
    body, n, visible, pre = basis
    d = row["diagnostics"]
    assert d["missing_chars"] == n
    v = d.get("verify") or {}
    meta = v.get("meta") or {}
    calls, strings, hashes = extract_requests(row, n)
    clean_text = {k: han(s) for k, s in strings.items()}
    direct = clean_text["direct"]
    winner = meta.get("missing_chars", direct)
    assert len(winner) == n
    assert han(row["final"]) == (winner + visible if pre else visible + winner)
    if len(direct) == n:
        assert han(row["fast"]) == (direct + visible if pre else visible + direct)
    else:
        assert not row["fast"] and d["first_source"] == "poem_fast_length_mismatch"
    base = f"[POEM]\n《诗经》填空。请按原序输出缺失汉字（共{n}字），不要标点和已知句。\n" + body
    expected = {"direct": base}
    scores = meta.get("scores", {})
    decision = meta.get("verify_decision", "suffix")
    assert decision in ("suffix", "score", "first_valid", "anchor_and_title")
    out = dict(f=int(row["fast_grade"] == "correct"), g=int(row["final_grade"] == "correct"),
               changed=int(row["fast"] != row["final"]), calls=calls, nreq=len(row["requests"]),
               cut=sum(x.get("finish_reason") == "length" for x in row["requests"]),
               fast_len=len(direct), dec=decision, overlap=common(winner, visible),
               ms=round(row["final_ms"], 2), fast_ms=round(row["fast_ms"], 2))
    # Count only complete clauses on each side, without exporting widths or text.
    clauses = re.findall(r"[＿_\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002a6df]+", body)
    it = iter(winner)
    present = [c for c in clauses if all(x not in "_＿" for x in c)]
    filled = ["".join(next(it) if x in "_＿" else x for x in c)
              for c in clauses if any(x in "_＿" for x in c)]
    out["full_repeat"] = sum(c in present for c in filled)
    out["one_apart"] = sum(any(len(c) == len(y) >= 3 and sum(x != b for x,b in zip(c,y)) == 1
                              for y in present) for c in filled)
    out["similar_clauses"] = sum(any(len(c) == len(y) >= 3 and sum(x != b for x,b in zip(c,y)) <= 1
                                    for y in present) for c in filled)
    if len(filled) == 2 * len(present):
        left, right = filled[:len(present)], filled[len(present):]
        out["two_blocks"] = [sum(x == y for x, y in zip(p, q)) for p, q in
                             ((present, left), (present, right), (left, right))]
        out["blocks_mismatch"] = [sum(a != b for a,b in zip(c, y)) + abs(len(c)-len(y))
                                  for c,y in zip(left, right)]
    out["fill_dup"] = len(filled) - len(set(filled))
    out["blanks"] = len(filled)
    out["known"] = len(present)
    if not v:
        assert not pre and ev(row, "poem_recall")[0]["outcome"] == "valid_suffix"
    else:
        assert v["selected"] and v["source"] == "verse_title"
        attempts = meta["attempts"]
        alt = next(x["alternate"] for x in attempts if "alternate" in x)
        orig = list(dict.fromkeys([visible[:8], visible[-8:], visible[:12], visible[-4:]]))[:2]
        cues = orig.copy()
        if alt:
            candidates = (visible[j:j+8] for j in range(1, len(visible)-8))
            cues[1] = max((s for s in candidates if s not in orig), key=lambda s: len(set(s)))
        expected["forward2"] = base
        names = []
        for j in range(2):
            expected["anchor"+str(j)] = "[POEM]\n《诗经》请背诵包含“"+cues[j]+"”的原诗。从篇首连写全篇汉字，不要篇名和标点。"
            expected["name"+str(j)] = "[POEM]\n《诗经》请根据片段“"+orig[j]+"”回答完整篇名，按部类·分节·篇名书写，保留间隔号，只给一行。"
            title = strings["name"+str(j)].split("\n")[0].strip(" 《》")
            parts = title.split("·")
            assert len(title) <= 40 and len(parts) == 3 and all(p and han(p) == p for p in parts)
            names.append(title)
        out["names"] = ("same" if names[0] == names[1] else "same_tail" if
                        names[0].split("·")[-1] == names[1].split("·")[-1] else "different")
        for j,title in enumerate(dict.fromkeys(names)):
            expected["title"+str(j)] = "[POEM]\n《诗经》完整背诵《"+title+"》。从篇首连写全篇汉字，不要篇名和标点。"
        pool = meta["origins"]
        assert all(t in ALLOWED for sources in pool.values() for t in sources)
        assert set(han(c) for c in meta["candidates"]) == {
            (h+visible if pre else visible+h) for h in pool}
        alignments = {}
        for key, text in clean_text.items():
            got = {s for s, src in pool.items() if key in src}
            if key.startswith(("anchor", "title")):
                cue = (cues if key.startswith("anchor") else orig)[int(key[-1])]
                fills, alignments[key] = assess(text, visible, n, pre, cue)
                assert got == fills and len(fills) <= 1
            elif key in ("direct", "forward2"):
                assert got == ({text} if len(text) == n else set())
        selected = sorted(pool[winner])
        out.update(alt=alt, options=len(pool), chosen=selected,
                   forward_len=len(clean_text["forward2"]), fills=alignments,
                   retry_equal=direct == clean_text["forward2"],
                   retry_overlap=common(direct, clean_text["forward2"]),
                   same_anchors=clean_text["anchor0"] == clean_text["anchor1"],
                   same_titles=clean_text.get("title1") == clean_text["title0"],
                   echo=clean_text["anchor0"] == visible,
                   identical_guess=len(set(names))==1,
                   body_distinct=len(set(clean_text[k] for k in alignments)),
                   duplicate_routes=[[k,l] for k in alignments for l in alignments
                                     if k < l and clean_text[k] == clean_text[l]],
                   anchor_title_same=any(clean_text[a] == clean_text[b] for a in selected if a.startswith("anchor")
                                          for b in selected if b.startswith("title")))
        if scores:
            assert len(pool) == 2 and set(scores) == set(pool)
            loser = next(h for h in scores if h != winner)
            out.update(delta=round(scores[winner] - scores[loser], 5),
                       disagree=sum(x != y for x,y in zip(loser,winner)), rejected=sorted(pool[loser]))
        else:
            assert len(pool) == 1
        if out["g"]:
            out["filtered_same"] = [k for k in clean_text if not k.startswith("name")
                                     and k not in selected and winner in clean_text[k]]
    assert set(expected) == set(hashes)
    assert all(sha256(s.encode("utf8")).hexdigest() == hashes[k] for k,s in expected.items())
    return out, clean_text


def main():
    result = {}
    with zipfile.ZipFile("../gen2_dev_only.zip") as z:
        for i,x,y in pairs("poem"):
            assert x["id"] == y["id"] and x["kind"] == y["kind"] == "poem"
            _, bank, index = x["id"].split("-")
            assert bank.isdigit() and index.isdigit()
            prompt = json.loads(z.read(f"dev/{bank}/cards.json"))[int(index)-1]["prompt"]
            basis = parse(prompt)
            left, ltext = analyze(x, basis)
            right, rtext = analyze(y, basis)
            result[i] = dict(n=basis[1], known=len(basis[2]), pre=basis[3], a=left, b=right,
                             same_fast=x["fast"] == y["fast"], same_final=x["final"] == y["final"],
                             final_diff=sum(c != d for c, d in zip(han(x["final"]), han(y["final"]))),
                             same_raw=ltext["direct"] == rtext["direct"],
                             changed_channels=sorted(k for k in set(ltext) | set(rtext)
                                                     if ltext.get(k) != rtext.get(k)))
    assert len(result) == 56
    print(json.dumps(result, ensure_ascii=True, separators=(",", ":")))


main()
