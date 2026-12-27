"""Output checks independent of the neural votes. No eval, imports or execution of generated code."""

from __future__ import annotations
import ast, re, math
from fractions import Fraction
from decimal import Decimal


def exact_integer(code, raw, *, rational=False):
    """Recover a provably integral rational or a cancelled common pi factor.
    A near-integer alone is insufficient. Reject opaque code or unknown semantics.
    """
    try:
        if not isinstance(raw, (float, int)) or isinstance(raw, bool) or len(code) > 2048:
            return None
        close = float(raw)
        if not math.isfinite(close):
            return None
        if not rational and (close.is_integer() or not 0 < abs(close - round(close)) < 1e-9):
            return None
        tree = ast.parse(code)
        if len(tree.body) > 40 or len(list(ast.walk(tree))) > 180:
            return None
        variables = {}
        imported = False
        pi_name = False
        last = None

        def read(x):
            if isinstance(x, ast.Name) and x.id in variables:
                return variables[x.id]
            if isinstance(x, ast.Constant) and type(x.value) is int and abs(x.value) < 10**12:
                return Fraction(x.value), 0
            if isinstance(x, ast.Constant) and type(x.value) is float:
                literal = ast.get_source_segment(code, x)
                if not re.fullmatch(r"\d{1,9}\.\d{1,12}", literal or ""):
                    raise ValueError()
                return Fraction(literal), 0
            if (
                isinstance(x, ast.Attribute)
                and x.attr == "pi"
                and isinstance(x.value, ast.Name)
                and x.value.id == "math"
                and imported
            ) or (pi_name and isinstance(x, ast.Name) and x.id == "pi"):
                return Fraction(1), 1
            if isinstance(x, ast.UnaryOp) and isinstance(x.op, (ast.USub, ast.UAdd)):
                a, b = read(x.operand)
                return (-a if isinstance(x.op, ast.USub) else a), b
            if isinstance(x, ast.BinOp):
                a, p = read(x.left)
                b, q = read(x.right)
                if isinstance(x.op, ast.Add) and p == q:
                    return a + b, p
                if isinstance(x.op, ast.Sub) and p == q:
                    return a - b, p
                if isinstance(x.op, ast.Mult):
                    return a * b, p + q
                if isinstance(x.op, ast.Div) and b:
                    return a / b, p - q
                if isinstance(x.op, ast.Pow) and not q and b.denominator == 1 and abs(b) <= 4:
                    if max(a.numerator.bit_length(), a.denominator.bit_length()) > 512:
                        raise ValueError()
                    return a ** int(b), p * int(b)
            raise ValueError()

        for i, stmt in enumerate(tree.body):
            if isinstance(stmt, ast.Import) and [(n.name, n.asname) for n in stmt.names] == [
                ("math", None)
            ]:
                imported = True
                continue
            if (
                isinstance(stmt, ast.ImportFrom)
                and stmt.module == "math"
                and not stmt.level
                and [(n.name, n.asname) for n in stmt.names] == [("pi", None)]
            ):
                pi_name = True
                continue
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                name = stmt.targets[0].id
                if name in ("pi", "math", "print"):
                    return None
                z = read(stmt.value)
                if (
                    max(z[0].numerator.bit_length(), z[0].denominator.bit_length()) > 512
                    or abs(z[1]) > 12
                ):
                    return None
                variables[name] = z
            elif i == len(tree.body) - 1 and isinstance(stmt, ast.Expr):
                y = stmt.value
                if (
                    isinstance(y, ast.Call)
                    and isinstance(y.func, ast.Name)
                    and y.func.id == "print"
                    and len(y.args) == 1
                    and not y.keywords
                ):
                    y = y.args[0]
                last = read(y)
            else:
                return None
        if last is not None and "result" in variables and variables["result"] != last:
            return None
        value, pi = variables.get("result", last)
        if rational:
            return value if not pi and float(value) == close else None
        if pi or value.denominator != 1 or int(value) != round(close):
            return None
        return int(value)
    except (ValueError, TypeError, ArithmeticError, RecursionError, SyntaxError):
        return None


def preserve_fast(result, fast):
    """Protect exact public fast numbers when a close cluster representative differs by roundoff."""
    if result.get("source") != "fast_plus_multi_calc_agree" or not fast:
        return result
    try:
        a, b = Decimal(fast), Decimal(result["chosen"])
        if not a.is_finite() or not b.is_finite() or a == b:
            return result
        # Never globally round. The independently returned numeric fast answer must
        # also have strictly fewer fractional digits, and cover a few floating ULPs.
        if a.as_tuple().exponent <= b.as_tuple().exponent:
            return result
        if abs(a - b) > Decimal.from_float(min(1e-9, 8 * math.ulp(float(b)))):
            return result
        if (not a or not b) or abs(a - b) > abs(b) * Decimal("1e-12"):
            return result
        return dict(result, chosen=fast, exact_fast=True)
    except (ArithmeticError, ValueError, TypeError):
        return result
