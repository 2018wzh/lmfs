"""Windows single-writer ledger. No response bodies, credentials or HTTP errors in logs."""

from w4gate import *
import ast, base64, datetime as dt, itertools, os, time, threading, requests, yaml, msvcrt
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

L = S / "ecnu_ledger.json"
lock = threading.Lock()
now = lambda: dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))


def save():
    tmp = L.with_suffix(".tmp")
    tmp.write_text(dump(ledger), encoding="utf8")
    os.replace(tmp, L)


def tasks(n):
    tests = {r["id"]: r for f in (T / "tests").glob("*.jsonl") for r in rows(f)}
    groups = []
    for k in ["riddle", "code", "math"]:
        chosen = []
        families = {}
        for item in sorted(
            refs(k),
            key=lambda x: len(x["solution"]) + len(x["input"]["prompt"]),
            reverse=True,
        ):
            families.setdefault(item["family"], []).append(item)
        for r in (
            v for batch in itertools.zip_longest(*families.values()) for v in batch if v
        ):
            x = r["input"]
            p = x["prompt"].removesuffix("答案：").strip()
            a = r["final"]
            if k == "code":
                p = p.split("请从头输出")[0]
                cases = []
                for t in ast.parse(tests[r["id"]]["target"]).body:
                    try:
                        e = t.test
                        if isinstance(e, ast.BoolOp):
                            e = e.values[0]
                        if not isinstance(e.ops[0], ast.Eq) or not isinstance(
                            e.left, ast.Call
                        ):
                            continue
                        cases.append(
                            (ast.unparse(e.left), ast.literal_eval(e.comparators[0]))
                        )
                    except (AttributeError, ValueError):
                        continue
                if len(cases) < 3:
                    continue
                cases = sorted(cases, key=lambda t: len(t[0]))
                cases = [cases[0], cases[1], cases[-1]]
                p += (
                    "\n改为分析边界测试，不写代码。按顺序求这些调用的返回值，answer 为 JSON 数组："
                    + dump([c for c, _ in cases])
                )
                a = [v for _, v in cases]
            p += "\n忽略原题输出格式。只返回 JSON 对象，solution 写简洁可核验的完整解法和易错点，answer 写最终答案。"
            img = x["image"]
            if (
                len(p.encode()) > 8000
                or not safe(k, x["prompt"], r["final"], img)
                or not safe(k, p, a, img)
            ):
                continue
            key = sha(dump([k, p, img]).encode())
            if key in ledger["calls"]:
                continue
            chosen.append(
                dict(
                    key=key,
                    id=r["id"],
                    kind=k,
                    prompt=p,
                    image=img,
                    expected=a,
                    reference=r["solution"],
                    bank52_leakage_hits=0,
                )
            )
            if len(chosen) >= n:
                break
        groups.append(chosen)
    return [j for batch in itertools.zip_longest(*groups) for j in batch if j]


def verify(j, data, model):
    k = j["kind"]
    content = data["choices"][0]["message"]["content"].strip()
    ans = json.loads(content[content.index("{") : content.rindex("}") + 1])
    a = ans["answer"]
    s = ans["solution"]
    match = (
        Fraction(str(a)) == Fraction(str(j["expected"]))
        if k == "math"
        else dump(a) == dump(j["expected"])
    )
    if (
        match
        and isinstance(s, str)
        and len(s) >= 15
        and secret not in s
        and safe(k, s, a)
    ):
        with lock, (S / "ecnu_candidates.jsonl").open("a", encoding="utf8") as f:
            print(
                dump(
                    dict(
                        **j,
                        answer=a,
                        solution=s,
                        model=model,
                        verification="answer_match_explanation_pending",
                    )
                ),
                file=f,
            )
        return "matched"
    return "rejected"


def run(j, model="ecnu-max"):
    k = j["kind"]
    key = j["key"]
    content = j["prompt"]
    if j["image"]:
        raw = (T / j["image"]).read_bytes()
        if j["image"] != "images/" + sha(raw) + ".png":
            raise ValueError()
        content = [
            dict(
                type="image_url",
                image_url={
                    "url": "data:image/png;base64," + base64.b64encode(raw).decode()
                },
            ),
            dict(type="text", text=content),
        ]
    for attempt in range(4):
        with lock:
            h = now().hour
            if (phase == "night" and 7 <= h < 22) or (
                phase == "pilot" and not 8 <= h < 22
            ):
                return
            if key in ledger["calls"] and (
                attempt == 0 or ledger["calls"][key]["state"] != "429"
            ):
                return
            reserve = 200
            if ledger["charged_upper"] + reserve > 10000 or (
                phase == "pilot" and ledger["day_upper"] + reserve > min(3000, 8000)
            ):
                return
            rec = dict(
                phase=phase,
                kind=k,
                model=model,
                at=now().isoformat(),
                state="reserved",
                upper=reserve,
                attempt=attempt + 1,
            )
            ledger["calls"][key] = rec
            ledger["charged_upper"] += reserve
            if phase == "pilot":
                ledger["day_upper"] += reserve
            save()
        cost = reserve
        state = "unknown"
        info = {}
        try:
            resp = requests.post(
                url,
                headers={"Authorization": "Bearer " + secret},
                json=dict(
                    model=model,
                    messages=[dict(role="user", content=content)],
                    max_tokens=1500,
                    thinking={"type": "disabled"},
                    temperature=0.2,
                ),
                timeout=150,
                allow_redirects=False,
            )
            if resp.status_code == 429:
                cost = 0
                state = "429"
            elif resp.status_code != 200:
                state = str(resp.status_code)
            else:
                data = resp.json()
                u = data["usage"]
                inp, out = int(u["prompt_tokens"]), int(u["completion_tokens"])
                cached = int(
                    (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                )
                if not 0 <= cached <= inp or out < 0:
                    raise ValueError()
                rate = 300 if model == "ecnu-max" else 80
                cost = round(
                    (inp - cached * 0.9 + out * 4)
                    * rate
                    * (2 if phase == "pilot" else 1)
                    / 1e6,
                    6,
                )
                info = dict(input=inp, output=out, cached=cached)
                state = "invalid"
                state = verify(j, data, model)
        except Exception:
            pass
        with lock:
            rec.update(state=state, upper=cost, **info)
            ledger["charged_upper"] = round(ledger["charged_upper"] + cost - reserve, 6)
            if phase == "pilot":
                ledger["day_upper"] = round(ledger["day_upper"] + cost - reserve, 6)
            save()
            print(k, state, cost, flush=True)
        if state != "429":
            return
        time.sleep(5 * 2**attempt)


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase not in ("pilot", "night"):
        raise ValueError()
    if phase == "night":
        while 7 <= now().hour < 22:
            time.sleep(15)
    guard = open(S / "ecnu.lock", "a+b")
    msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
    ledger = (
        json.loads(L.read_bytes())
        if L.exists()
        else dict(charged_upper=0, day_upper=0, calls={})
    )
    cfg = yaml.safe_load((Path.home() / ".omp/agent/models.yml").read_text("utf8"))[
        "providers"
    ]["ecnu"]
    url = cfg["baseUrl"].rstrip("/") + "/chat/completions"
    if url != "https://chat.ecnu.edu.cn/open/api/v1/chat/completions":
        raise ValueError("endpoint")
    secret = cfg["apiKey"]
    jobs = tasks(8 if phase == "pilot" else 100)
    model = sys.argv[2] if len(sys.argv) > 2 else "ecnu-max"
    with ThreadPoolExecutor({"ecnu-max": 2, "ecnu-plus": 3}[model]) as pool:
        for i in range(0, len(jobs), 6):
            list(pool.map(lambda j: run(j, model), jobs[i : i + 6]))
            if (
                sum(
                    x["state"] in ("unknown", "401", "403", "400", "402")
                    for x in ledger["calls"].values()
                )
                >= 3
            ):
                break

