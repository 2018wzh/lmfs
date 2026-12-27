import sys, json, random, re, math, itertools, unicodedata
from pathlib import Path

V = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V / "runtime"))
from contracts import prompt_protocol as pp
from harness import sandbox as sb

# w4gate depends on parent contracts
del sys.modules["contracts"]
sys.path.pop(0)
from w4gate import safe, sha, refs, dump, rows, idx
from data_factory.audit_v4_harvest import check_file_leakage

D = V / "data_gen_v2"
R = random.Random(1808)


def row(k, f, p, t, **kw):
    return dict(
        kind=k, prefix=p.splitlines()[0], prompt=p, target=t, meta=dict(family=f, **kw)
    )


def audit(path):
    a = list(rows(path))
    assert len(a) == len({x["prompt"] for x in a})
    assert all(safe(x["kind"], x["prompt"], x["target"]) for x in a)
    b = check_file_leakage(path.name, a, idx)
    assert not b["bank52_leakage_hits"]
    return dict(b, sha256=sha(path.read_bytes()))


def save(name, items, n):
    out = {}
    for x in items:
        if safe(x["kind"], x["prompt"], x["target"]):
            out.setdefault(x["prompt"], x)
        if len(out) == n:
            break
    assert len(out) == n, (name, len(out))
    path = D / (name + "_v2.jsonl")
    path.write_bytes("".join(dump(x) + "\n" for x in out.values()).encode())
    print(name, n, flush=True)
    return audit(path)


ops = {
    "flip": "[r[::-1] for r in g]",
    "rotate": "[list(r) for r in zip(*g[::-1])]",
    "mirror": "g[::-1]",
    "slide": "[sorted(r,key=bool) for r in g]",
    "gravity": "[list(r) for r in zip(*(sorted(c,key=bool) for c in zip(*g)))]",
    "tile": "[r*2 for r in g]*2",
    "scale": "[[x for x in r for _ in range(2)] for r in g for _ in range(2)]",
    "crop": "[r[min(j for r in g for j,x in enumerate(r) if x):1+max(j for r in g for j,x in enumerate(r) if x)] for r in g if any(r)]",
    "fill": "[[v if a<i<b and c<j<d else x for j,x in enumerate(r)] for i,r in enumerate(g)]",
    "swap": "[[{A:B,B:A}.get(x,x) for x in r] for r in g]",
    "remap": "[[B if x==A else x for x in r] for r in g]",
    "count": "[[len(set(sum(g,[]))-{0})]]",
    "majority": "[[max(sorted(set(z)-{0}),key=z.count)]]",
    "connect": "[[max(r) if any(r) and r.index(max(r))<=j<len(r)-r[::-1].index(max(r)) else 0 for j in range(len(r))] for r in g]",
    "border": "[[B if i in (0,len(g)-1) or j in (0,len(r)-1) else x for j,x in enumerate(r)] for i,r in enumerate(g)]",
    "checker": "[[g[0][(i+j)%2] for j in range(len(r))] for i,r in enumerate(g)]",
    "xor": "[[x^y for x,y in zip(r,r[len(r)//2:])] for r in g]",
    "and": "[[x&y for x,y in zip(r,r[len(r)//2:])] for r in g]",
    "largest": "[[x if x==max(set(z)-{0},key=z.count) else 0 for x in r] for r in g]",
    "smallest": "[[x if x==min(set(z)-{0},key=z.count) else 0 for x in r] for r in g]",
}


def arc():
    import numpy as np

    for i in itertools.count():
        f = list(ops)[i % len(ops)]
        A, B = R.sample(range(1, 10), 2)
        second = (
            R.choice(["flip", "rotate", "mirror", "slide"])
            if i // 20 % 2
            and f
            not in (
                "count",
                "majority",
                "checker",
                "border",
                "fill",
                "flip",
                "rotate",
                "mirror",
                "slide",
                "gravity",
            )
            else None
        )
        if f in ("xor", "and"):
            second = R.choice(["rotate", "mirror", None])
        code = "def transform(grid):\n    g=grid\n"
        if f in ("largest", "smallest", "majority"):
            code += "    z=sum(g,[])\n"
        if f == "fill":
            code += "    a,b=[i for i,r in enumerate(g) if sum(x!=0 for x in r)>2]\n    v=max(g[a])\n    c=g[a].index(v)\n    d=len(g[a])-1-g[a][::-1].index(v)\n"
        expr = ops[f].replace("A", str(A)).replace("B", str(B))
        code += "    " + (
            "g=" + expr + "\n    return " + ops[second] if second else "return " + expr
        )
        pairs = []
        while len(pairs) < 3 + i % 3:
            h, w = [R.randint(3, 7 if f in ("scale", "tile") else 15) for _ in range(2)]
            if f in ("xor", "and"):
                w = 2 * R.randint(3, 7)
            x = np.array(R.choices([0, 0, 0, A, B, R.randint(1, 9)], k=h * w)).reshape(
                h, w
            )
            y = x.copy()
            if f == "slide":
                y = np.array([[0] * list(r).count(0) + [v for v in r if v] for r in x])
            elif f == "gravity":
                y[:] = 0
                for j, r in enumerate(x.T):
                    if r.any():
                        y[h - np.count_nonzero(r) :, j] = r[r != 0]
            elif f == "tile":
                y = np.tile(x, (2, 2))
            elif f == "scale":
                y = x.repeat(2, 0).repeat(2, 1)
            elif f in ("crop", "fill"):
                if min(h, w) < 5:
                    continue
                a, c = R.randint(0, h - 4), R.randint(0, w - 4)
                b, d = R.randint(a + 3, h), R.randint(c + 3, w)
                x[:] = 0
                x[a:b, c:d] = R.randint(1, 9)
                y = x.copy()
                x[a + 1 : b - 1, c + 1 : d - 1] = 0
                if f == "crop":
                    y = x[a:b, c:d]
            elif f in ("swap", "remap"):
                y[x == A] = B
                if f == "swap":
                    y[x == B] = A
            elif f in ("largest", "smallest", "count"):
                x[:] = 0
                for j, v in zip(range(0, w, 2), R.sample(range(1, 10), 9)):
                    x[: R.randint(1, h), j] = v
                vals, counts = np.unique(x[x > 0], return_counts=True)
                if f == "count":
                    y = np.array([[len(vals)]])
                else:
                    val = (max if f == "largest" else min)(counts)
                    if list(counts).count(val) > 1:
                        continue
                    y = np.where(x == vals[list(counts).index(val)], x, 0)
            elif f == "majority":
                counts = np.bincount(x.ravel())
                counts[0] = 0
                if list(counts).count(max(counts)) > 1:
                    continue
                y = np.array([[counts.argmax()]])
            elif f == "connect":
                x[:] = 0
                y[:] = 0
                for r in R.sample(range(h), R.randint(1, h)):
                    a = R.randrange(w - 2)
                    b = R.randrange(a + 2, w)
                    x[r, [a, b]] = R.randint(1, 9)
                    y[r, a : b + 1] = x[r, a]
            elif f == "border":
                y[[0, -1], :] = B
                y[:, [0, -1]] = B
            elif f == "checker":
                u, v = R.sample(range(1, 10), 2)
                y = np.where(np.indices(x.shape).sum(0) % 2, v, u)
                x = y.copy()
                x[1:, :] = 0
            elif f in ("xor", "and"):
                x = (x != 0).astype(int)
                l, r = np.hsplit(x, 2)
                y = l ^ r if f == "xor" else l & r
            for op in (f, second):
                if op == "flip":
                    y = np.fliplr(y)
                if op == "rotate":
                    y = np.rot90(y, -1)
                if op == "mirror":
                    y = np.flipud(y)
                if op == "slide" and second:
                    y = np.array([sorted(r, key=bool) for r in y])
            if np.array_equal(x, y) or not y.any():
                continue
            pair = (x.tolist(), y.tolist())
            if pair not in pairs:
                pairs.append(pair)
        (test, ans) = pairs.pop()
        res = sb.run_arc_program(code, pairs, test)
        assert res.get("passed") == len(pairs) and res["test_output"] == ans, (f, res)
        raw = (
            "".join(
                f"--Example {j}--\nINPUT:\n{dump(a)}\nOUTPUT:\n{dump(b)}\n"
                for j, (a, b) in enumerate(pairs, 1)
            )
            + "--Test Input--\n"
            + dump(test)
        )
        yield row(
            "arc",
            f + ("+" + second if second else ""),
            pp.build_arc_program_prompt(raw),
            code,
            test_output=ans,
            train=len(pairs),
        )


def maths():
    for i in itertools.count():
        a, b, c = R.sample(range(3, 45), 3)
        n = R.randint(5, 23)
        k = R.randint(2, n - 1)
        m = R.choice([97, 101, 233, 997, 1009])
        d = math.gcd(a, b)
        questions = [
            (
                "mod",
                f"求({a}^{b}+{b}^{c})除以{m}的余数。",
                f"Find ({a}^{b}+{b}^{c}) mod {m}.",
                f"(pow({a},{b},{m})+pow({b},{c},{m}))%{m}",
                (a**b + b**c) % m,
            ),
            (
                "lcm",
                f"1至{a * b * c}中有多少整数能被{a}或{b}整除？",
                f"Count integers from 1 through {a * b * c} divisible by {a} or {b}.",
                f"import math\n{a * b * c}//{a}+{a * b * c}//{b}-{a * b * c}//math.lcm({a},{b})",
                c * (a + b - d),
            ),
            (
                "committee",
                f"{n}人中选{k}人并指定一人任队长，有几种方法？",
                f"Choose {k} of {n} people and designate one member captain. How many outcomes?",
                f"import math\nmath.comb({n},{k})*{k}",
                n * math.comb(n - 1, k - 1),
            ),
            (
                "probability",
                f"{a}红{b}蓝球中随机不放回抽两球，异色概率约成最简分数后分子是多少？",
                f"Draw two balls without replacement from {a} red and {b} blue. Give the reduced numerator of the probability of mixed colors.",
                f"from fractions import Fraction\nFraction({a}*{b},({a}+{b})*({a + b - 1})//2).numerator",
                2 * a * b // math.gcd(2 * a * b, (a + b) * (a + b - 1)),
            ),
            (
                "recurrence",
                f"x₀={a}，每次翻倍再加{b}，第{n}次操作后是多少？",
                f"Start at {a}. Double then add {b}, repeating {n} times. Find the result.",
                f"({a}+{b})*2**{n}-{b}",
                (a + b) * (1 << n) - b,
            ),
            (
                "system",
                f"{a}x+{b}y={a * n + b * c}，x-y={n - c}，求xy。",
                f"Solve {a}x+{b}y={a * n + b * c}, x-y={n - c}. Find xy.",
                f"x=({a * n + b * c}+{b}*({n - c}))//{a + b}\nx*(x-({n - c}))",
                n * c,
            ),
            (
                "roots",
                f"x²-{a}x+{b}=0的两根立方和是多少？",
                f"Sum the cubes of both roots of x²-{a}x+{b}=0.",
                f"{a}**3-3*{a}*{b}",
                a * (a * a - 3 * b),
            ),
            (
                "area",
                f"原点、({a},{b})、({c},{n})所成三角形面积的两倍是多少？",
                f"Twice the triangle area with vertices (0,0),({a},{b}),({c},{n})?",
                f"abs({a}*{n}-{b}*{c})",
                abs(b * c - n * a),
            ),
            (
                "space",
                f"求点({a},-{b},{c})到({n},{k},0)的距离平方。",
                f"Squared distance from ({a},-{b},{c}) to ({n},{k},0)?",
                f"({a}-{n})**2+({b}+{k})**2+{c}**2",
                sum(x * x for x in (n - a, k + b, c)),
            ),
            (
                "work",
                f"甲乙单独完成一项工程各需{a}和{b}天。合作{c}项同样工程需多少整天（向上取整）？",
                f"Two workers take {a} and {b} days per job alone. Round up days together for {c} jobs at constant rates.",
                f"-(-{c}*{a}*{b}//({a}+{b}))",
                (a * b * c + a + b - 1) // (a + b),
            ),
            (
                "paths",
                f"从(0,0)每步向右或上走一格至({n},{a})，不经过({k},1)有几条路径？",
                f"Count unit up/right paths from (0,0) to ({n},{a}) avoiding ({k},1).",
                f"from math import comb\ncomb({n + a},{n})-({k}+1)*comb({n - k + a - 1},{a - 1})",
                math.comb(n + a, a)
                - math.comb(k + 1, 1) * math.comb(n - k + a - 1, n - k),
            ),
            (
                "graph",
                f"完全图K{a + b}中删除一个{a}顶点子集内部所有边，剩多少三角形？",
                f"In K{a + b} remove all edges internal to a fixed set of {a} vertices. How many triangles remain?",
                f"from math import comb\ncomb({b},3)+{a}*comb({b},2)",
                math.comb(a + b, 3) - math.comb(a, 3) - b * math.comb(a, 2),
            ),
        ]
        f, zh, en, t, y = questions[i % len(questions)]
        q = [zh, en][(i // len(questions)) % 2]
        res = sb.eval_math_calc(t)
        assert res.get("result") == y, (t, res, y)
        yield dict(row("math", f, pp.build_math_calc_prompt(q), t), final=str(y))


def poems():
    allowed = {int(r["family"][-3:]) for r in refs("poem")}
    books = json.loads((V.parent / "v5/raw/shijing.json").read_bytes())
    assert len(allowed) == 274 and len(books) == 305

    def parts(b):
        for p in b["content"]:
            yield re.findall("[㐀-鿿]+", unicodedata.normalize("NFKC", p))

    def grams(s):
        return {s[j : j + 3] for j in range(len(s) - 2)}

    denied = set()
    blocked = set()
    candidates = []
    lookup = {}
    for i, b in enumerate(books, 1):
        for words in parts(b):
            s = "".join(words)
            if i not in allowed:
                denied.update(grams(s))
                blocked.update(w for w in words if len(w) >= 2)
                continue
            for a, b in zip(words, words[1:]):
                lookup.setdefault((0, a), set()).add(b)
                lookup.setdefault((1, b), set()).add(a)
                candidates.append((i, a, b))
    R.shuffle(candidates)
    for i, a, b in candidates:
        if (
            min(len(a), len(b)) < 3
            or a == b
            or grams(a + b) & denied
            or any(w in a + b for w in blocked)
        ):
            continue
        if len(lookup[0, a]) + len(lookup[1, b]) != 2:
            continue
        for f, raw, t in [
            ("forward", a + "，" + "＿" * len(b) + "。", b),
            ("reverse", "＿" * len(a) + "，" + b + "。", a),
        ]:
            assert (
                pp.reconstruct_poem(raw, t).replace("，", "").replace("。", "") == a + b
            )
            yield row("poem", f, pp.build_poem_prompt(raw), t, work=i)


def codes():
    for i in itertools.count():
        a, b = R.sample(range(2, 18), 2)
        f = i % 8
        name = [
            "stairs",
            "segments",
            "parse",
            "queue_load",
            "masks",
            "reachable",
            "coins",
            "windows",
        ][f]
        arg = ["n", "s", "s", "xs", "xs", "edges", "n", "s"][f]

        def case(j):
            n = j * 8
            xs = R.choices(range(32), k=j * 2)
            s = "".join(R.choices("abcd", k=j * 2))
            if f == 0:
                return n, sum(
                    math.comb(u + v, u)
                    for u in range(n + 1)
                    for v in range(n + 1)
                    if a * u + b * v == n
                )
            if f == 1:
                return s, sum(
                    s[l:r].count("a") == a % 4 and (r - l) % b == 0
                    for l in range(len(s))
                    for r in range(l + 1, len(s) + 1)
                )
            if f == 2:
                return ", ".join(map(str, xs)), sum(
                    (a * k + b) * v for k, v in enumerate(xs)
                )
            if f == 3:
                return xs, max(
                    [0] + [sum(min(x, a) - b for x in xs[k:]) for k in range(len(xs))]
                )
            if f == 4:
                return xs, sum(
                    1 for u, v in itertools.combinations(xs, 2) if (u ^ v) & a == b & a
                )
            if f == 5:
                edges = [(x % 18, y % 18) for x, y in zip(xs, xs[1:])] + [(a, b)]
                seen = {a}
                for _ in range(18):
                    seen |= {v for u, v in edges if u in seen and v != b}
                return edges, len(seen)
            if f == 6:
                return n, sum((n - a * u) % b == 0 for u in range(n // a + 1))
            return s, sum(len(set(s[l : l + a])) == b for l in range(len(s) - a + 1))

        q, t = [
            (
                f"从0走到非负整数n，每步加{a}或{b}，返回有序走法数，空走法计1。",
                f"d=[1]+[0]*n\nfor i in range(1,n+1):\n    d[i]=sum(d[i-k] for k in ({a},{b}) if i>=k)\nreturn d[n]",
            ),
            (
                f"Count nonempty substrings by position with length divisible by {b} containing exactly {a % 4} copies of 'a'.",
                f"return sum(s[i:i+k].count('a')=={a % 4} for k in range({b},len(s)+1,{b}) for i in range(len(s)-k+1))",
            ),
            (
                f"解析逗号分隔的十进制整数，容许空格，空串返回0。求下标i（从0起）权重为{a}i+{b}的加权和。",
                f"return sum(({a}*i+{b})*int(x) for i,x in enumerate(s.split(',')) if x.strip())",
            ),
            (
                f"Start empty. For each nonnegative arrival x add min(x,{a}) jobs then serve up to {b}. Return final backlog.",
                f"n=0\nfor x in xs:\n    n=max(0,n+min(x,{a})-{b})\nreturn n",
            ),
            (
                f"统计i<j且(xs[i] XOR xs[j])按位与{a}等于{b & a}的整数对数。",
                f"d={{}}\nn=0\nfor x in xs:\n    k=x&{a}\n    n+=d.get(k^{b & a},0)\n    d[k]=d.get(k,0)+1\nreturn n",
            ),
            (
                f"Given directed integer pairs, count vertices reachable from {a}, including itself, after deleting vertex {b}.",
                f"seen={{{a}}}\nq=[{a}]\nwhile q:\n    x=q.pop()\n    for u,v in edges:\n        if u==x and v!={b} and v not in seen:\n            seen.add(v)\n            q.append(v)\nreturn len(seen)",
            ),
            (
                f"用不限量的{a}和{b}面额硬币凑非负整数n，不计顺序，返回方案数。",
                f"d=[1]+[0]*n\nfor k in ({a},{b}):\n    for i in range(k,n+1):\n        d[i]+=d[i-k]\nreturn d[n]",
            ),
            (
                f"Count length-{a} windows of s with exactly {b} distinct characters. Include overlaps.",
                f"return sum(len(set(s[i-{a}:i]))=={b} for i in range({a},len(s)+1))",
            ),
        ][f]
        if (f == 7 and (b > 4 or b > a)) or (f == 3 and b >= a):
            continue
        sig = f"def {name}({arg}):"
        src = sig + "\n    " + t.replace("\n", "\n    ")
        tests = "\n".join(
            f"assert {name}({x!r}) == {y}" for x, y in map(case, [0, 1, 3, 5, 9, 13])
        )
        r = sb.verify_code(src, tests)
        assert r.get("passed") == 6 and all(not x["stdout"] for x in r["cases"]), r
        yield row("code", name, pp.build_code_prompt(q + "\n" + sig), src, tests=tests)


if __name__ == "__main__":
    D.mkdir(exist_ok=True)
    if "--all" in sys.argv:
        save("arc_program", arc(), 1500)
        save("math_calc", maths(), 1200)
        save("poem_shijing", poems(), 1000)
    save("code_python", codes(), 600)
