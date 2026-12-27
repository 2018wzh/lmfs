"""Conservative checks on explicit public constraints only."""

import ast
import re
from decimal import Decimal, localcontext
from fractions import Fraction
from collections import Counter


def numeric(value):
    try:
        q = Fraction(str(value))
        with localcontext() as ctx:
            ctx.prec = 30
            return format(Decimal(q.numerator) / q.denominator, "f")
    except (ValueError, ZeroDivisionError, OverflowError):
        return ""


def signature(code):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return code
    # Inline numeric facts only in straight-line assignments. Alias spelling and
    # temporary variables should not turn one formula into independent evidence.
    if all(
        isinstance(s, ast.Assign)
        and len(s.targets) == 1
        and isinstance(s.targets[0], ast.Name)
        for s in tree.body
    ):
        facts = {}

        class Facts(ast.NodeTransformer):
            def visit_Name(self, node):
                return facts.get(node.id, node)

        body = []
        for stmt in tree.body:
            stmt.value = Facts().visit(stmt.value)
            name = stmt.targets[0].id
            if (
                name != "result"
                and isinstance(stmt.value, ast.Constant)
                and type(stmt.value.value) in (int, float)
            ):
                facts[name] = stmt.value
            else:
                facts.pop(name, None)
                body.append(stmt)
        if body:
            tree.body = body
    bound = {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    names = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in bound:
            n.id = names.setdefault(n.id, "v" + str(len(names)))
        elif isinstance(n, ast.Constant) and type(n.value) is float:
            try:
                n.value = str(Fraction(str(n.value)))
            except ValueError:
                return code
        elif isinstance(n, ast.Constant) and type(n.value) is int:
            n.value = str(n.value)
    return ast.dump(tree)


def representative(old, new):
    """Only replace values that round to the same binary float."""
    try:
        a, b = Fraction(old), Fraction(new)
        if float(a) == float(b) and b.denominator < a.denominator:
            return numeric(b)
    except (ValueError, ZeroDivisionError, OverflowError):
        pass
    return old


def backcheck(prompt, value):
    """Require a unique solution, including dimension agreement for conversion."""
    try:
        x = Fraction(str(value))
        text = re.sub(r"\s+", "", prompt).replace("−", "-")
        eq = re.findall(
            r"(?<![a-zA-Z0-9.+*/-])([+-]?\d*)[×*]?x([+-]\d+)?=([+-]?\d+)(?![\d.+*/-])",
            text,
        )
        if not eq:
            eq = re.findall(
                r"(?:^|[:：,，。])([+-]?\d*)[×*]?x()=([+-]?\d+)(?![\d.+*/-])", text
            )
        if (
            len(eq) == 1
            and text.count("=") == 1
            and not re.search(
                r"(?:求|计算|问)(?!x(?:的值)?[?？。]?$|解|方程)[^，。]*[+\-*/×÷²]",
                text.split("=", 1)[1],
            )
        ):
            a, b, c = eq[0]
            k = int(a + "1" if a in ("", "+", "-") else a)
            return bool(k) and k * x + int(b or 0) == int(c)
        units = {
            "km": ("L", 1000),
            "m": ("L", 1),
            "cm": ("L", Fraction(1, 100)),
            "mm": ("L", Fraction(1, 1000)),
            "千米": ("L", 1000),
            "米": ("L", 1),
            "厘米": ("L", Fraction(1, 100)),
            "kg": ("M", 1000),
            "g": ("M", 1),
            "千克": ("M", 1000),
            "克": ("M", 1),
            "小时": ("T", 3600),
            "分钟": ("T", 60),
            "秒": ("T", 1),
        }
        u = "(" + "|".join(units) + ")"
        m = re.fullmatch(
            r"(?:请将|将)?(\d+(?:\.\d+)?)"
            + u
            + r"(?:等于多少|换算成|=多少|=)"
            + u
            + r"[?？。]?",
            text,
        )
        if m:
            n, a, b = m.groups()
            return (
                units[a][0] == units[b][0]
                and Fraction(n) * units[a][1] == x * units[b][1]
            )
        m = re.fullmatch(
            r"(?:共有|原有|总共)(\d+)([个本只件]),?(?:，)?(?:用去|拿走|卖出)(\d+)\2[，,]?还剩多少\2[？?]?",
            text,
        )
        return bool(m and x >= 0 and x + int(m[3]) == int(m[1]))
    except (ValueError, ZeroDivisionError):
        return False


def valid_short(prompt, answer):
    if not answer:
        return False
    text = (
        prompt.split("\n提示：")[0].replace("两句", "二句").replace("两个字", "二个字")
    )
    chars = re.sub(r"[\s,，、。；;]", "", answer)
    for n, unit in re.findall(
        r"(?:答案(?:为|是|共)?|限|猜|打|填|共|要求|^)([一二三四五六七八九十]|\d+)个?(字|句|分句|汉字)",
        text,
    ):
        count = int(n) if n.isdigit() else "一二三四五六七八九十".index(n) + 1
        if unit.endswith("句"):
            if len(re.split("[，,。；;]", answer.rstrip("。"))) != count:
                return False
        elif len(chars) != count:
            return False
    m = re.search(r"(?:每句|每分句)([一二三四五六七八九十\d])字", text)
    if m:
        n = int(m[1]) if m[1].isdigit() else "零一二三四五六七八九十".index(m[1])
        if any(
            len(part.strip()) != n
            for part in re.split("[，,。；;]", answer.rstrip("。"))
        ):
            return False
    if re.search("猜(?:一个|一条)?成语|四字成语", text) and not re.fullmatch(
        "[一-鿿]{4}", answer
    ):
        return False
    if re.search("人名|地名|动物名|植物名|国家名", text) and not re.fullmatch(
        "[一-鿿a-zA-Z·]{1,24}", answer
    ):
        return False
    if re.search("只(?:填|写|输出)数字", text) and not answer.isdigit():
        return False
    for pos, ch in re.findall(
        r"第([一二三四五六七八九\d])个?字[为是]「?([一-鿿])", text
    ):
        i = int(pos) if pos.isdigit() else "零一二三四五六七八九".index(pos)
        if not 0 < i <= len(chars) or chars[i - 1] != ch:
            return False
    m = re.search(r"[「“](.+?)[」”]中有几个[「“](.)[」”]", text)
    if m and answer != str(m[1].count(m[2])):
        return False
    for a, b in re.findall(r"[「“](.)[」”](?:必须)?在[「“](.)[」”]之前", text):
        if a not in chars or b not in chars or chars.index(a) >= chars.index(b):
            return False
    return True


def code_error(code, prompt, name):
    def returns(body):
        return any(
            isinstance(s, ast.Return)
            and s.value is not None
            or isinstance(s, ast.If)
            and returns(s.body)
            and returns(s.orelse)
            for s in body
        )

    fn = next(
        (
            f
            for f in ast.parse(code).body
            if isinstance(f, ast.FunctionDef) and f.name == name
        ),
        None,
    )
    if not fn:
        return "missing_entry"
    if not re.search(r"原地|in.place|->\s*None|无返回", prompt, re.I) and not returns(
        fn.body
    ):
        if not any(
            isinstance(s, (ast.Try, ast.Match, ast.Yield, ast.While))
            for s in ast.walk(fn)
        ):
            return "fallthrough"
    banned = re.findall(
        r"(?:禁止|不得|不能|不允许|不可|without|do not use)\s*(?:使用|调用|using)?\s*[\x60]?([a-zA-Z_]\w*|[*/%+])",
        prompt,
        re.I,
    )
    for n in ast.walk(fn):
        op = {
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "/",
            ast.Mod: "%",
            ast.Add: "+",
        }.get(type(n))
        if (
            op in banned
            or getattr(n, "id", None) in banned
            or getattr(n, "attr", None) in banned
        ):
            return "forbidden"


def check_assert(line, prompt):
    try:
        expr = ast.parse(line).body[0].test
        call, y = expr.left, expr.comparators[0]
        if not isinstance(call, ast.Call):
            call, y = y, call
        args = [ast.literal_eval(a) for a in call.args] + [
            ast.literal_eval(a.value) for a in call.keywords
        ]
        y = ast.literal_eval(y)
        if len(args) == 1 and type(args[0]) is int:
            for low, high in re.findall(
                r"(-?\d+)\s*(?:<=|≤)\s*[a-zA-Z_]\w*\s*(?:<=|≤)\s*(-?\d+)", prompt
            ):
                if not int(low) <= args[0] <= int(high):
                    return False
        if (
            len(args) == 2
            and re.search("长度相同|等长", prompt)
            and all(isinstance(a, (list, str, tuple)) for a in args)
        ):
            if len(args[0]) != len(args[1]):
                return False
        for x in args:
            if type(x) is int:
                if ("正整数" in prompt and "非负整数" not in prompt and x <= 0) or (
                    "非负" in prompt and x < 0
                ):
                    return False
            if isinstance(x, (list, str, tuple)):
                if not x and re.search(r"非空|non.empty", prompt, re.I):
                    return False
                if (
                    "矩阵" in prompt
                    and isinstance(x, list)
                    and (
                        not x
                        or not all(
                            isinstance(r, list) and r and len(r) == len(x[0]) for r in x
                        )
                    )
                ):
                    return False
                if (
                    "方阵" in prompt
                    and isinstance(x, list)
                    and not all(isinstance(r, list) and len(r) == len(x) for r in x)
                ):
                    return False
                if "互不相同" in prompt and len(set(x)) != len(x):
                    return False
                if re.search(
                    "重新排列|重排|返回.*排序后的|permutation of", prompt, re.I
                ) and Counter(x) != Counter(y):
                    return False
        if (
            "一一映射" in prompt
            and isinstance(y, dict)
            and len(set(y.values())) != len(y)
        ):
            return False
        if re.search("返回.*(?:个数|数量|长度)", prompt) and (type(y) != int or y < 0):
            return False
        return True
    except (ValueError, TypeError, IndexError, AttributeError, SyntaxError):
        return False


def metamorphic(line, prompt):
    """Transform only public examples with an explicitly stated invariant."""
    if not re.search(
        "顺序无关|不受.*顺序影响|order.independent|双射重命名不变", prompt, re.I
    ):
        return
    try:
        tree = ast.parse(line)
        call = tree.body[0].test.left
        if len(call.args) != 1 or call.keywords:
            return
        arg = ast.literal_eval(call.args[0])
        if not isinstance(arg, (list, str)):
            return
        if "双射重命名不变" in prompt:
            keys = list(dict.fromkeys(arg))
            mapping = dict(zip(keys, keys[::-1]))
            other = [mapping[c] for c in arg]
            if isinstance(arg, str):
                other = "".join(other)
        else:
            other = arg[::-1]
        if other == arg:
            return
        call.args[0] = ast.parse(repr(other), mode="eval").body
        return ast.unparse(tree)
    except (ValueError, TypeError, IndexError, AttributeError, SyntaxError):
        return
