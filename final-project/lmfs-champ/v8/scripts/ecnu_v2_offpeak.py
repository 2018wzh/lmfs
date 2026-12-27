"""One Windows writer. Each attempted request permanently consumes 20 reserved credits."""

from factory18 import (
    V,
    pp,
    row,
    sb,
    sha,
    dump,
    rows,
    safe,
    refs,
    check_file_leakage,
    idx,
)
from w4gate import T, S
import ast, base64, datetime as dt, json, msvcrt, os, re, sys, time, requests, yaml
from fractions import Fraction
from pathlib import Path

O = S / "w18_night"
clock = lambda: dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
start = dt.datetime(2026, 12, 25, 22, 5, tzinfo=clock().tzinfo)
end = start.replace(day=26, hour=6, minute=55)


def atomic(p, b):
    t = p.with_suffix(".tmp")
    t.write_bytes(b)
    os.replace(t, p)


def jobs():
    tests = {
        x["id"]: x["target"] for p in (T / "tests").glob("*.jsonl") for x in rows(p)
    }
    calc = {
        x["id"]: x["prompt"]
        for p in (T / "calculation").glob("*.jsonl")
        for x in rows(p)
    }
    groups = []
    for k in ["code", "math", "picture"]:
        g = []
        for r in sorted(refs(k), key=lambda r: -len(r["solution"])):
            x = r["input"]
            p = x["prompt"]
            a = str(r["final"])
            im = x["image"]
            if k == "math":
                if r["id"] not in calc:
                    continue
                p = calc[r["id"]]
                if not p.startswith("[CALC]"):
                    continue
            if k == "code" and (r["id"] not in tests or not p.startswith("[CODE]")):
                continue
            if k == "picture":
                p += "\n只输出最简答案。"
            if (
                len(p.encode()) > 6000
                or not safe(k, p, a, im)
                or not safe(k, x["prompt"], a, im)
            ):
                continue
            if im:
                raw = (T / im).read_bytes()
                if im != "images/" + sha(raw) + ".png" or len(raw) > 1500000:
                    continue
            g.append((k, p, im, a, tests.get(r["id"], "")))
            if len(g) == 150:
                break
        groups.append(g)
    for i in range(450):
        if i < 150:
            for g in groups:
                if i < len(g):
                    yield g[i]
        theme = ["脑筋急转弯", "谐音谜", "拆字谜", "字谜"][i % 4]
        yield (
            "riddle",
            f"原创10道不同的中文{theme}，场景为{['厨房', '校园', '车站', '田野', '超市', '书房', '山林', '办公室', '公园', '运动场', '海边', '古代市集', '剧场', '动物园', '家庭', '工厂', '街道', '农场', '花园'][i % 19]}，编号{i}，围绕生活中的不同事物。每题线索充分，答案唯一。只输出JSON数组，每项为[题目,最短答案]，不要解释。",
            "",
            "",
            "",
        )


def validate(j, s):
    k, p, im, a, tests = j
    if k == "riddle":
        for pair in json.loads(s):
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            q, t = pair
            if (
                not all(isinstance(x, str) for x in pair)
                or not 5 <= len(q) <= 120
                or not 1 <= len(t) <= 12
                or t in q
                or re.search(r"[\r\n\[\]]", q + t)
            ):
                continue
            prompt = pp.build_riddle_prompt(q) + "\n只输出最简答案。"
            if safe(k, q, t) and safe(k, prompt, t):
                yield row(k, "synthetic", prompt, t)
        return
    if not safe(k, p, s, im):
        return
    if k == "picture":
        obj = json.loads(s)
        s, caption = obj["answer"], obj["caption"]
        if (
            not isinstance(caption, str)
            or not 1 <= len(caption) <= 96
            or not safe(k, caption, a, im)
            or not safe(k, p, a, im)
        ):
            return
        if s != a or len(s) > 32:
            return
    elif k in ("math", "code"):
        if sb.check_ast_compliance(s) or len(s) > 3500:
            return
        for node in ast.walk(ast.parse(s)):
            if isinstance(node, ast.Name) and node.id in (
                "__import__",
                "eval",
                "exec",
                "open",
                "compile",
                "breakpoint",
            ):
                return
        if k == "math":
            if Fraction(str(sb.eval_math_calc(s)["result"])) != Fraction(a):
                return
        else:
            r = sb.verify_code(s, tests)
            if (
                not r.get("total")
                or r["passed"] != r["total"]
                or any(c["stdout"] for c in r["cases"])
            ):
                return
    out = row(k, "teacher", p, s)
    if im:
        out["image"] = im
    if k == "math":
        out["final"] = a
    if k == "picture":
        out["meta"]["caption"] = caption
    yield out


def rebuild():
    seen = set()
    counts = {}
    hits = 0
    for k in ("riddle", "code", "math", "picture"):
        batch = []
        for f in sorted(O.glob(k + "-*.part")):
            for x in rows(f):
                key = (x["prompt"], x.get("image", ""))
                if key in seen:
                    continue
                assert safe(k, key[0], x["target"], key[1])
                seen.add(key)
                batch.append(x)
        hits += check_file_leakage(k, batch, idx)["bank52_leakage_hits"]
        if hits:
            raise ValueError("audit")
        atomic(O / (k + ".jsonl"), "".join(dump(x) + "\n" for x in batch).encode())
        counts[k] = len(batch)
    atomic(
        O / "audit.json",
        dump(
            dict(
                counts=counts,
                bank52_leakage_hits=hits,
                reserved=20 * len(list(O.glob("*.reserve"))),
            )
        ).encode(),
    )
    return counts


def main():
    if "--check" in sys.argv:
        from collections import Counter

        print(Counter(j[0] for j in jobs()))
        return
    if sys.argv[1:] != ["--night"]:
        raise ValueError("use --night")
    O.mkdir(exist_ok=True)
    guard = open(O / "writer.lock", "a+b")
    msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
    while clock() < start:
        time.sleep(10)
    cfg = yaml.safe_load((Path.home() / ".omp/agent/models.yml").read_text("utf8"))[
        "providers"
    ]["ecnu"]
    url = cfg["baseUrl"].rstrip("/") + "/chat/completions"
    if url != "https://chat.ecnu.edu.cn/open/api/v1/chat/completions":
        raise ValueError("endpoint")
    counts = rebuild()
    errors = 0
    for j in jobs():
        k, p, im, _, _ = j
        if k == "riddle" and counts[k] >= 2000:
            continue
        stem = k + "-" + sha(dump([p, im]).encode())
        reserve = O / (stem + ".reserve")
        if reserve.exists():
            continue
        if len(list(O.glob("*.reserve"))) >= 2500 or not start <= clock() < end:
            break
        content = p
        if im:
            data = base64.b64encode((T / im).read_bytes()).decode()
            content = [
                dict(
                    type="image_url",
                    image_url=dict(url="data:image/png;base64," + data),
                ),
                dict(
                    type="text",
                    text=p.removesuffix("\n只输出最简答案。")
                    + "\n仅返回JSON对象，caption为简短客观画面描述，answer为最简答案。"
                    if k == "picture"
                    else p,
                ),
            ]
        reserve.touch(exist_ok=False)
        try:
            r = requests.post(
                url,
                headers={"Authorization": "Bearer " + cfg["apiKey"]},
                json=dict(
                    model="ecnu-max",
                    messages=[dict(role="user", content=content)],
                    temperature=0.95 if k == "riddle" else 0.2,
                    thinking={"type": "disabled"},
                    max_tokens=1200,
                ),
                timeout=100,
                allow_redirects=False,
            )
            if r.status_code == 429:
                time.sleep(60)
            r.raise_for_status()
            obj = r.json()
            u = obj["usage"]
            if (u["prompt_tokens"] + 4 * u["completion_tokens"]) * 300 > 20000000:
                break
            s = obj["choices"][0]["message"]["content"].strip()
            errors = 0
            if cfg["apiKey"] in s:
                break
            batch = list(validate(j, s))
            if check_file_leakage(k, batch, idx)["bank52_leakage_hits"]:
                break
            atomic(
                O / (stem + ".part"), "".join(dump(x) + "\n" for x in batch).encode()
            )
            if len(list(O.glob("*.reserve"))) % 25 == 0:
                counts = rebuild()
        except requests.RequestException:
            errors += 1
            if errors >= 4:
                break
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            ArithmeticError,
            SyntaxError,
        ):
            pass
        time.sleep(4)
    rebuild()


if __name__ == "__main__":
    main()
