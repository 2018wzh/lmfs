"""Run only through remote_review.py. Output contains structural labels and counts.

Only the recorded student CALC requests are parsed. No submission is executed,
and no question text, answer text, code, literal, or reasoning text is returned.
"""
import ast
import zipfile
from decimal import Decimal


def number_shape(x):
    if not isinstance(x, (str, int, float)) or not re.fullmatch(r"[-+]?\d{1,32}(?:\.\d{1,24})?", str(x)):
        return "other"
    n = Decimal(str(x))
    if n == n.to_integral_value():
        return "integer"
    return "near_integer" if abs(n - n.to_integral_value()) < Decimal("1e-9") else "decimal"


def inspect_program(s, group):
    if not isinstance(s, str) or not s or len(s) > 12000:
        return ["missing"]
    s = re.sub(r"^\x60{3}(?:python|py)?\s*", "", s.strip()).removesuffix(chr(96)*3).strip()
    result = []
    m = re.search(r"\[\s*\[[\d,\s\[\]]+?\]\s*\]", s)
    if m:
        try:
            grid = json.loads(m.group())
            if (2 <= len(grid) <= 16 and all(type(r) == list and len(r) == len(grid[0]) for r in grid)
                    and all(type(v) is int for r in grid for v in r)):
                key = ("matrix", str(grid))
                result.append("grid_%d_%d_g%d" % (len(grid),len(grid[0]),group.setdefault(key,len(group))))
        except (ValueError, TypeError, RecursionError):
            pass
    try:
        tree = ast.parse(s)
        nodes = list(ast.walk(tree))
    except (SyntaxError, RecursionError, ValueError):
        return result + ["syntax"]
    calls = {"sum","zip","max","min","len","abs","int","float","range","set","round","sqrt","print",
             "sin","cos","acos","floor","ceil","count","factorial","comb","permutations",
             "combinations","median","sorted","sort","append","extend","add","deque","pop","popleft"}
    ops = Counter()
    bindings = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant):
            for target in stmt.targets:
                if isinstance(target,ast.Name) and type(stmt.value.value) in (int,float):
                    bindings[target.id] = stmt.value.value
    for n in nodes:
        if isinstance(n, ast.Call):
            name = n.func.id if isinstance(n.func,ast.Name) else getattr(n.func,'attr',None)
            if name in calls:
                ops[name] += 1
            if name == "max" and len(n.args)==1 and isinstance(n.args[0],ast.BinOp):
                ops["max_single_expression"] += 1
            if name == "sum" and n.args and isinstance(n.args[0],ast.GeneratorExp):
                if isinstance(n.args[0].elt, ast.Call) and getattr(n.args[0].elt.func,"id","")=="abs":
                    ops["sum_abs"] += 1
        elif isinstance(n, ast.BinOp):
            ops[type(n.op).__name__] += 1
            if isinstance(n.op,ast.Pow) and isinstance(n.right,ast.Constant) and n.right.value == 2:
                ops["square"] += 1
            if isinstance(n.op,ast.Div) and isinstance(n.right,ast.Attribute) and n.right.attr=="pi":
                ops["divide_pi"] += 1
        elif isinstance(n,ast.AugAssign):
            ops["update_"+type(n.op).__name__] += 1
        elif isinstance(n,ast.Subscript) and isinstance(n.value,ast.Subscript):
            ops["double_index"] += 1
        elif isinstance(n,ast.Compare):
            ops["compare"] += 1
        elif isinstance(n,ast.Attribute) and n.attr == "pi":
            ops["pi"] += 1
        elif isinstance(n,(ast.For,ast.While)):
            ops["loop"] += 1
        elif isinstance(n,ast.IfExp):
            ops["ternary"] += 1
        elif isinstance(n,ast.If):
            ops["branch"] += 1
        elif isinstance(n,ast.Return):
            ops["function_return"] += 1
        elif isinstance(n,ast.Dict):
            ops["dict"] += 1
        elif isinstance(n,ast.List) and n.elts and all(isinstance(x,ast.Constant) for x in n.elts):
            if all(type(x.value) is int for x in n.elts):
                key=("list",tuple(x.value for x in n.elts))
                ops["list_g%d" % group.setdefault(key,len(group))] += 1
            if all(isinstance(x.value,str) for x in n.elts):
                ops["strings"] += 1
        elif isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=="result" for x in n.targets):
            ops["result_var"] += 1
            if isinstance(n.value,ast.Constant):
                ops["fixed_output"] += 1
    if ops.get("pi",0)==0 and any(isinstance(n,ast.Name) and n.id=="pi" for n in nodes) and not any(isinstance(n,ast.ImportFrom) for n in nodes):
        result.append("free_pi")
    if any(isinstance(n,ast.Assign) and isinstance(n.value,ast.Compare) for n in nodes):
        used = {n.id for n in nodes if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
        unused = sum(1 for n in nodes if isinstance(n,ast.Assign) and isinstance(n.value,ast.Compare)
                     and not any(getattr(t,"id","") in used for t in n.targets))
        if unused:result.append("ignored_equations")
    if any(isinstance(n,ast.IfExp) and isinstance(n.orelse,ast.Subscript)
           and isinstance(n.orelse.value,ast.Subscript) and isinstance(n.orelse.value.slice,ast.BinOp)
           and isinstance(n.orelse.value.slice.op,ast.Add) for n in nodes):
        result.append("else_next_row")
    if any(isinstance(n,ast.List) and all(isinstance(t,ast.Tuple) and len(t.elts)==2 for t in n.elts)
           and len(n.elts)>2 for n in nodes):
        result.append("points")
    if any(isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and isinstance(n.slice, ast.BinOp)
           and isinstance(n.slice.op,ast.Sub) for n in nodes):
        result.append("offset_index")
    if any(isinstance(n,ast.Call) and getattr(n.func,"attr",None)=="append"
           and len(n.args)==1 and isinstance(n.args[0],ast.BinOp) and isinstance(n.args[0].op,ast.Add)
           and isinstance(n.args[0].left,ast.Subscript) and isinstance(n.args[0].right,ast.Subscript) for n in nodes):
        result.append("append_pair_sum")
    if any(isinstance(n, ast.Call) and getattr(n.func,"attr", None)=="append" and n.args
           and isinstance(n.args[0],ast.Tuple) for n in nodes):
        result.append("append_tuple")
    if any(isinstance(n,ast.BinOp) and isinstance(n.op,ast.Div) and isinstance(n.right,ast.BinOp)
           and isinstance(n.right.op,ast.Pow) for n in nodes):
        result.append("divide_by_power")
    if any(isinstance(n,ast.Name) and n.id=="result" and isinstance(n.ctx,ast.Store) for n in nodes):
        if not any(isinstance(n,ast.BinOp) and isinstance(n.op, ast.Div) for n in nodes):
            result.append("no_division")
    for target in tree.body:
        if isinstance(target,ast.Assign) and isinstance(target.value,ast.BinOp):
            rhs=target.value
            if isinstance(rhs.op,ast.Add) and isinstance(rhs.right,ast.BinOp) and isinstance(rhs.right.op,ast.Mult):
                result.append("add_product")
            if (isinstance(rhs.op,ast.Sub) and isinstance(rhs.left,ast.BinOp)
                    and isinstance(rhs.left.op,ast.Pow) and isinstance(rhs.right,ast.BinOp)
                    and isinstance(rhs.right.op,ast.Pow)):
                result.append("square_gap")
    if not any(isinstance(n,ast.Name) and n.id in {"result","print","answer"} for n in nodes):
        result.append("no_explicit_output")
    if len(bindings) >= 2:
        key = ("assigned",tuple(bindings.values()))
        result.append("inputs_g%d" % group.setdefault(key,len(group)))
    result.extend(f"{name}:{n}" for name,n in sorted(ops.items()))
    return result


def analyze(row, group):
    seen = {e["request"]:e["slot"] for e in ev(row,"calc_link")}
    by_id = {x.get("request_id"):x for x in row["requests"] if x.get("request_id")}
    structural = {slot:inspect_program(by_id.get(rid,{}).get("text"),group) for rid,slot in seen.items()}
    branches={e["source"]:e.get("code_hash") for e in ev(row,"math_branch")}
    certified={e.get("code_hash") for e in ev(row,"exact_number") if e.get("code_hash")}
    for slot, features in structural.items():
        if branches.get("CALC"+str(slot)) in certified:features.append("exact_certificate")
    native = ev(row,"native_segment")
    info = {}
    if native:
        seg = native[-1]
        c = by_id.get(seg.get("continuation"),{})
        ids = c.get("token_ids",[])
        info["boundary"] = ("none" if ids.count(248069)==0 else
                            "multiple" if ids.count(248069)>1 else
                            "reopened" if 248068 in ids else "single")
        info["received"] = bool(c)
        if seg.get("state")=="closed":
            # Only the endpoint's own recorded agreement flags are inspected.
            ds=ev(row,"native_decision")
            info["fast_agreement"]=bool(ds and ds[-1].get("fast_agrees"))
            info["supports"]=[v for v in (ds[-1].get("support") or []) if type(v) is int and 0<=v<6] if ds else []
            info["answer_tokens"]=int(seg["answer_tokens"])
            if ids.count(248069)==1:
                # Compare only final-answer suffixes across the same item's two runs.
                key=("closed_suffix",tuple(ids[ids.index(248069)+1:]))
                info["suffix_group"]=group.setdefault(key,len(group))
                tail=(c.get("text") or "").rpartition("</think>")
                if tail[1]:
                    visible=tail[-1].strip()
                    info["visible_shape"]=number_shape(visible)
                    info["equals_final"]=visible==row.get("final")
    v=row["diagnostics"].get("verify",{}).get("meta",{})
    clusters=[number_shape(c.get("value")) for c in v.get("clusters",[])]
    return dict(slots=structural, native=info, first_shape=number_shape(row["fast"]), end_shape=number_shape(row["final"]),
                cluster_shapes=clusters, rescued=row["fast_grade"]!="correct" and row["final_grade"]=="correct",
                correct=row["final_grade"]=="correct", changed=row["fast"]!=row["final"],
                requests=len(row["requests"]))


def task_features(text):
    # Labels only. The actual wording is never returned.
    terms = {
        "angle":r"angle|degrees?|角度", "x":r"\bx\b","distance":r"distance|length",
        "perimeter":r"perimeter","area":r"area","volume":r"volume",
        "height":r"height","count":r"how many|count","exposed":r"exposed|surface",
        "percent":r"percent","probability":r"probability","explicit_round":r"\bround\b",
        "median":r"median","mean":r"mean|average","equalize":r"equalize",
        "fold":r"fold","opposite":r"opposite","colored":r"green|blue|red|gold",
        "path":r"paths?|routes?|steps?","division_pi":r"divided by (?:pi|π)",
        "sum":r"sum","product":r"product|multiply","ratio":r"ratio",
        "minimize":r"smallest|minimum|fewest|shortest","maximize":r"largest|greatest|maximum",
        "transfer":r"move|pour","weighted":r"frequency|revenue|price",
        "symbol":r"symbols?|shapes?|equation","tile":r"tiling|domino","clock":r"clock",
        "pairs":r"pairs?","directions":r"arrows?|pointing","marked":r"marked|shaded",
        "form":r"squares?","cyclic":r"cyclic","vertices":r"vertices|vertex",
        "edges":r"edge|faces?","diagonal":r"diagonal","tangent":r"tangent","net":r"cube net"}
    return [k for k,v in terms.items() if re.search(v,text.splitlines()[0],re.I)]


summaries={}
with zipfile.ZipFile('../gen2_dev_only.zip') as source:
    for uid,first_run,second_run in pairs("math"):
        assert first_run["id"]==second_run["id"]
        _,bank,index=first_run['id'].split('-')
        public=json.loads(source.read(f'dev/{bank}/cards.json'))[int(index)-1]['prompt']
        group={}
        summaries[uid]=[analyze(row,group) for row in (first_run,second_run)]+[task_features(public)]
assert len(summaries)==56
print(json.dumps(summaries,separators=(",",":")))
