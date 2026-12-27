"""Run after the fixed remote_review.py prelude. Only de-identified features exit the process.
No import, evaluation or execution of student programs. No public prompts or answer keys are loaded.
"""
import ast
import zipfile
from itertools import combinations

OPS = ["rot90","flip_h","rot180","transpose","rot270","flip_v","anti_transpose","id"]
STATUS = {"failed":"f","cancelled":"c","done":"d","timeout":"t","error":"e",
          "rejected":"r","empty_or_error":"x","invalid_output_grid":"i","crashed":"u"}
def grid(s):
    s=s.strip()
    if s.startswith("["):
        try:v=json.loads(s)
        except ValueError:return None
    elif s and re.fullmatch(r"[\s0-9]+",s):
        v=[list(map(int,l.strip())) for l in s.splitlines() if l.strip()]
    else:return None
    if (not v or not v[0] or any(len(row)!=len(v[0]) for row in v)
        or any(type(q) is not int or not 0<=q<=9 for r in v for q in r)):return None
    return tuple(tuple(r)for r in v)

def inverse(g,i):
    if i==0:return tuple(zip(*g))[::-1]
    if i==1:return tuple(r[::-1]for r in g)
    if i==2:return tuple(r[::-1]for r in g[::-1])
    if i==3:return tuple(zip(*g))
    if i==4:return tuple(zip(*g[::-1]))
    if i==5:return g[::-1]
    if i==6:return tuple(zip(*g[::-1]))[::-1]
    if i==7:return g
    raise AssertionError

def gap(g,h):
    if g is None or h is None:return -2
    if (len(g),len(g[0]))!=(len(h),len(h[0])):return -1
    return sum(a!=b for r,s in zip(g,h)for a,b in zip(r,s))

def palette(g):
    return len(set(c for r in g for c in r))

def family(rule):
    if not rule:return None
    if rule in ('color_remap','crop_non_mode','crop_non_mode+color_remap','d4_fliph','d4_rot90',
                'd4_rot270','mirror_h','mirror_hv','object_relation_component'):return rule
    mask = re.search(r"\('mask', (\d+),",rule)
    if mask:return "mask."+['empty','both','either','xor','leftonly','equal','different'][int(mask[1])]
    picks=re.findall("'([a-z_]+)'",rule)
    allowed=set('wrap source mask paint extract line lines local repeat overlay split smaller area min max one both_sides ends unique span radius diag row col right left up down cross edges border outline center degree same diversity edge neighbor corners horizontal vertical inside halo perimeter empty top width height box_area unique_size tip corner_tip degree_diag touch holes both all first'.split())
    return '.'.join(p for p in picks if p in allowed) or 'rule'

def addr(node):
    if isinstance(node,ast.Name):return node.id
    if isinstance(node,ast.Subscript):return addr(node.value)
    return None

def cell(node):
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Name)
            and not isinstance(node.slice, ast.Slice) and not isinstance(node.value.slice, ast.Slice)):
        return node.value.value.id
    return None


def color_bound(node, names):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return {node.value}
    if cell(node) in names:
        return {"input"}
    if isinstance(node, ast.IfExp):
        a, b = color_bound(node.body, names), color_bound(node.orelse, names)
        if a is not None and b is not None:
            return a | b
    return None


def palette_screen(fn, pairs):
    """Static necessary condition for copies and constant-filled grids with cell writes."""
    nodes = list(ast.walk(fn))
    if (not isinstance(fn.body[-1], ast.Return) or not isinstance(fn.body[-1].value, ast.Name)
            or sum(isinstance(n, ast.Return) for n in nodes) != 1):
        return "unknown"
    inp, out = fn.args.args[0].arg, fn.body[-1].value.id
    names = {inp, out}
    if inp == out:
        return "unknown"
    pure = set("range len list set min max abs reversed zip enumerate sum any all sorted int".split())
    if any(isinstance(n, (ast.Attribute, ast.Delete, ast.AugAssign, ast.NamedExpr, ast.Try,
                          ast.Lambda, ast.ClassDef, ast.With, ast.AnnAssign)) for n in nodes):
        return "unknown"
    if any(isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.func.id not in pure)
           for n in nodes):
        return "unknown"
    if any(isinstance(n, ast.Name) and n.id == inp and not isinstance(n.ctx, ast.Load) for n in nodes):
        return "unknown"
    definitions = [n for n in fn.body if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == out]
    if len(definitions) != 1 or sum(isinstance(n, ast.Name) and n.id == out
                                    and isinstance(n.ctx, ast.Store) for n in nodes) != 1:
        return "unknown"
    init = definitions[0].value
    if not isinstance(init, ast.ListComp) or len(init.generators) != 1:
        return "unknown"
    c, expr = init.generators[0], init.elt
    copied = (not c.ifs and isinstance(c.iter, ast.Name) and c.iter.id == inp
              and isinstance(c.target, ast.Name) and isinstance(expr, ast.Subscript)
              and isinstance(expr.value, ast.Name) and expr.value.id == c.target.id
              and isinstance(expr.slice, ast.Slice)
              and expr.slice.lower is expr.slice.upper is expr.slice.step is None)
    if copied:
        allowed = set()
    elif (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult)
          and isinstance(expr.left, ast.List) and len(expr.left.elts) == 1
          and isinstance(expr.left.elts[0], ast.Constant) and type(expr.left.elts[0].value) is int):
        allowed = {expr.left.elts[0].value}
    else:
        return "unknown"
    # Over-approximate all possible writes regardless of branch predicates.
    stores = {n for n in nodes if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)}
    for n in nodes:
        if isinstance(n, ast.Assign):
            for target in n.targets:
                if target in stores and cell(target) == out:
                    bound = color_bound(n.value, names)
                    if bound is None:
                        return "unknown"
                    stores.remove(target)
                    allowed |= bound
    if stores:
        return "unknown"
    for x, y in pairs:
        if copied and (len(x), len(x[0])) != (len(y), len(y[0])):
            return "shape_conflict"
        needs = ({b for left, right in zip(x, y) for a, b in zip(left, right) if a != b}
                 if copied else colors(y))
        if needs - allowed - (colors(x) if "input" in allowed else set()):
            return "impossible"
    return "undecided"


def colors(g):
    return {v for row in g for v in row}
def public(prompt):
    dec=json.JSONDecoder()
    examples=[]
    for m in re.finditer(r"--Example \d+--\s*INPUT:\s*",prompt):
        x,l=dec.raw_decode(prompt[m.end():])
        tail=prompt[m.end()+l:]
        o=re.match(r"\s*OUTPUT:\s*",tail)
        y,_=dec.raw_decode(tail[o.end():])
        examples.append((tuple(map(tuple,x)),tuple(map(tuple,y))))
    m=re.search(r"--Test Input--\s*",prompt)
    test,_=dec.raw_decode(prompt[m.end():])
    assert examples
    return examples,tuple(map(tuple,test))

def shape(g): return len(g),len(g[0])
def hist(g): return Counter(c for row in g for c in row)
def traits(x,y):
    flags=set()
    if shape(x)==shape(y):
        flags.add('same')
        cells=[(a,b)for left,right in zip(x,y)for a,b in zip(left,right)]
        if all(not a or a==b for a,b in cells):flags.add('kept')
        if all(a or not b for a,b in cells):flags.add('nobgfill')
        if all(not a or b for a,b in cells):flags.add('noerase')
        if all(not a or not b or a==b for a,b in cells):flags.add('noinkrecolor')
        if all(bool(a)==bool(b)for a,b in cells):flags.add('mask')
        if all(Counter(row)==Counter(r)for row,r in zip(x,y)):flags.add('rowbag')
        if all(Counter(row)==Counter(r)for row,r in zip(zip(*x),zip(*y))):flags.add('colbag')
    elif all(a<=b for a,b in zip(shape(x),shape(y))): flags.add('grow')
    elif all(a>=b for a,b in zip(shape(x),shape(y))): flags.add('shrink')
    if hist(x)==hist(y):flags.add('hist')
    if colors(x)==colors(y):flags.add('colors')
    if colors(y)<=colors(x):flags.add('subset')
    if colors(y)-colors(x):flags.add('newink')
    if palette(y)>1:flags.add('multi')
    if palette(y)==1:flags.add('mono')
    if palette(y)>palette(x):flags.add('inc')
    if palette(y)<palette(x):flags.add('dec')
    if palette(y)==palette(x):flags.add('equal')
    if y==y[::-1]:flags.add('vertical')
    if y==inverse(y,1):flags.add('horizontal')
    if y==inverse(y,3):flags.add('symmetric')
    if len(set(y))==1:flags.add('sameline')
    if len(set(zip(*y)))==1:flags.add('samecolumn')
    if all(v==0 for r in (y[0],y[-1])for v in r)and all(row[0]==row[-1]==0 for row in y):flags.add('border')
    return flags

def check_public(ps,x,g,h,views):
    expected=set.intersection(*(traits(a,b)for a,b in ps))
    shape_set={shape(b)for _,b in ps}
    mode='same' if 'same' in expected else 'fixed' if len(shape_set)==1 else 'variable'
    if len(shape_set)==1: expected.add('fixedsize')
    if len({palette(b)for a,b in ps})==1: expected.add('fixedc')
    if len({tuple(sorted(colors(b)))for a,b in ps})==1:expected.add('fixedpalette')
    def violations(candidate):
        got=traits(x,candidate)
        if shape(candidate) in shape_set:got.add('fixedsize')
        if palette(candidate)==palette(ps[0][1]):got.add('fixedc')
        if colors(candidate)==colors(ps[0][1]):got.add('fixedpalette')
        return expected-got
    c=[violations(w)for w in views.values()]
    fast_d=violations(g);last_d=violations(h)
    used={a for a,b in ps}
    count_set={palette(y)for _,y in ps}
    def color_ok(y):
        return palette(y)in count_set if len(count_set)==1 else (1 in count_set or palette(y)>1)
    good_sym = set(views.values()) if 'symmetric' in expected else set()
    good_sym = [v for v in good_sym if inverse(v,3)==v]
    return dict(sym=len(good_sym),sym_fast=g in good_sym,mode=mode,count=len(ps),traits=sorted(expected),copy=(g==x),match=any(g==y for a,y in ps),
                seen=(x in used),fv=sorted(fast_d),lv=sorted(last_d),passviews=sum(not v for v in c),
                allbad=sorted(set.intersection(*c))if c else [],fits=sum(color_ok(v) for v in views.values()),
                difference=gap(g,x),fgood=color_ok(g),lgood=color_ok(h))

def program(s,ps):
    # Each feature names a syntactic pattern, not inferred functional equivalence.
    s=s.strip()
    if s.startswith(chr(96)*3):s="\n".join(s.splitlines()[1:-1])
    try:tree=ast.parse(s)
    except (ValueError,SyntaxError):return 'bad',None
    sig=ast.dump(tree)
    f=next((n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='transform'),None)
    if not f or not f.args.args:return 'entry',sig
    nodes=list(ast.walk(f))
    funcs={n.func.id for n in nodes if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)}
    names={n.attr for n in nodes if isinstance(n,ast.Attribute)}
    out=next((n.value for n in reversed(f.body) if isinstance(n,ast.Return)),None)
    outname=addr(out)
    init=next((v.value for v in f.body if isinstance(v,ast.Assign)and isinstance(v.targets[0],ast.Name)and addr(v.targets[0])==outname),out)
    stores=[n for n in nodes if isinstance(n,ast.Assign)and isinstance(n.targets[0],ast.Subscript)]
    values={type(n.value).__name__ for n in stores}
    indices=[i.slice for n in stores for i in ast.walk(n.targets[0]) if isinstance(i,ast.Subscript)]
    slices=[n for n in nodes if isinstance(n,ast.Slice)]
    neg=any(isinstance(n.step,ast.UnaryOp) and isinstance(n.step.op,ast.USub)for n in slices)
    flags=[]
    if isinstance(init,ast.ListComp):
        if isinstance(init.elt,ast.BinOp)and isinstance(init.elt.op,ast.Mult)and isinstance(init.elt.left,ast.List):flags.append('base')
        elif isinstance(init.elt,ast.Subscript)and isinstance(init.elt.slice,ast.Slice):flags.append('cpy')
        elif isinstance(init.elt,ast.ListComp):flags.append('nest')
    if 'zip' in funcs:flags.append('zip')
    if 'reversed' in funcs or neg:flags.append('rev')
    if 'append' in names:flags.append('app')
    if 'sum' in funcs:flags.append('sum')
    if 'sorted' in funcs or 'sort' in names:flags.append('sort')
    if 'index' in names:flags.append('index')
    if 'count' in names:flags.append('count')
    if any(isinstance(n,ast.GeneratorExp) for n in nodes):flags.append('gen')
    if any(isinstance(n,ast.While)for n in nodes):flags.append('while')
    if any(isinstance(n,ast.Mod)for n in nodes):flags.append('mod')
    if any(isinstance(n,ast.FloorDiv)for n in nodes):flags.append('div')
    if any(isinstance(n,ast.BinOp)for n in indices):flags.append('offset')
    if 'Constant' in values:flags.append('const')
    if 'Subscript' in values:flags.append('read')
    if 'IfExp' in values:flags.append('cond')
    if 'set'in funcs or any(isinstance(n,(ast.Set,ast.SetComp))for n in nodes):flags.append('set')
    if {'min','max'} & funcs:flags.append('ext')
    if any(isinstance(n,ast.Slice)and (n.lower or n.upper)for n in nodes):flags.append('slice')
    if any(isinstance(n,ast.If) for n in nodes):flags.append('if')
    if isinstance(out,ast.List):flags.append('list')
    if len([n for n in nodes if isinstance(n,ast.Return)])>1:flags.append('multi')
    if not flags:
        if isinstance(out,ast.ListComp):flags.append("comp")
        elif isinstance(out,ast.Name):flags.append("var")
        else:flags.append("exp")
    contradiction=palette_screen(f,ps)
    if contradiction=='impossible':flags.append('noColor')
    elif contradiction=='shape_conflict':flags.append('noShape')
    elif contradiction=='undecided':flags.append('screen')
    return '+'.join(flags),sig

def one(row,ps):
    events={n:ev(row,n)for n in ['dispatch','response','arc_rules','arc_programs','arc_d4','arc_public_check','arc_budget','arc_batch','final_decision']}
    sent={r['order']:r['request']for r in events['dispatch']}
    returned={r['request_id']:r for r in row['requests']}
    assert len(sent)==len(events['dispatch']) and len(returned)==len(row['requests'])
    assert set(returned)=={r['request']for r in events['response']if r['status']=='ok'}
    assert set(returned)<=set(sent.values())
    assert all(sha256(returned[r['request']]['text'].encode('utf8','replace')).hexdigest()==r['response_sha']for r in events['response']if r['status']=='ok')
    g=grid(row['fast']);h=grid(row['final'])
    assert g and h
    rule=events['arc_rules'][0]['rule']
    src=events['final_decision'][0]['source']
    assert src in ('arc_cpu_solver','arc_fast_grid','arc_d4_vote_4','arc_d4_vote_8')
    out=dict(s=src,c=family(rule),x=gap(g,h),f=bool(row['fast_grade']=='correct'),q=bool(row['final_grade']=='correct'),
             t=round(row['fast_ms']),m=round(row['final_ms']),n=len(returned),lim=sent[1]and returned[sent[1]]['max_tokens'],
             mono=palette(g)==1,cut=sum(r['finish_reason']=='length' for r in returned.values()))
    if rule:
        assert len(sent)==len(returned)==1 and src=='arc_cpu_solver'
        meta=row['diagnostics']['verify']['meta']
        out['cnt']=meta.get('candidates')
        out['checked']=meta.get('candidates_checked')
        return out,[],{}
    p=events['arc_programs'][0]
    assert not p['passing'] and len(p['statuses'])==3
    out['ps']=''.join(STATUS[v]for v in p['statuses'])
    sig=[]; out['pf']=[]
    for i in range(2,5):
        req=returned.get(sent[i])
        if req:
            z,program_id=program(req['text'],ps)
            out['pf'].append(z)
            sig.append(program_id)
        else:out['pf'].append('-')
    out['unique']=len(set(sig))
    out['budget']=events['arc_budget'][0]['program_ms']
    batch=events['arc_batch'][0]
    attempted=batch['attempted']
    assert len(sent)==4+len(attempted)
    counters=Counter()
    views={}
    invalid=[]
    for n,op in enumerate(attempted,5):
        idx=OPS.index(op)
        req=returned.get(sent[n])
        if req is None:continue
        v=grid(req['text'])
        if v is None:
            invalid.append(idx)
            continue
        canonical=inverse(v,idx)
        views[idx]=canonical
        counters[canonical]+=1
    assert len(views)+len(invalid)==batch['completed']
    out['batch']=[len(attempted),batch['completed'],batch['cancelled'],batch['errors']]
    out['bad']=invalid
    out['byop']=list(views)
    out['votes']=sorted(counters.values(),reverse=True)
    out['asfast']=counters[g]
    out['asfinal']=[i for i,v in views.items()if v==h]
    out['samecolor']=sum(palette(v)==palette(g)for v in views.values())
    out['monoViews']=sum(palette(v)==1 for v in views.values())
    out['diffShape']=sum(gap(v,g)<0 for v in views.values())
    out['new']=len(set(views.values())-{g})
    dist=[gap(v,g)for v in views.values()if gap(v,g)>0]
    out['minGap']=min(dist,default=None)
    out['alt']=bool(events['arc_public_check']and events['arc_public_check'][0]['changed'])
    if counters:
        d4=events['arc_d4'][0]
        assert d4['valid_votes']==len(views) and d4['winner_votes']==max(out['votes'])
        assert d4['keep_prior']==(src=='arc_fast_grid')
    else:assert not events['arc_d4']
    if src.startswith('arc_d4'):
        stored={grid(k):n for k,n in row['diagnostics']['verify']['meta']['vote_counts'].items()}
        assert stored==counters and h in counters
        assert counters[h]==(events['arc_public_check'][0]['new_votes'] if out['alt'] else out['votes'][0])
    return out,sig,views

def scan():
    res={}
    dev=zipfile.ZipFile('../gen2_dev_only.zip')
    for uid,x,y in pairs('arc'):
        assert re.fullmatch('[a-f0-9]{12}',uid)
        assert x['id']==y['id'] and re.fullmatch('bank-[0-9]{2}-[0-9]{2}',x['id'])
        _,bank,index=x['id'].split('-')
        prompt=json.loads(dev.read('dev/'+bank+'/cards.json'))[int(index)-1]['prompt']
        ps,test=public(prompt)
        left,p1,v1=one(x,ps);right,p2,v2=one(y,ps)
        left.update(check_public(ps,test,grid(x['fast']),grid(x['final']),v1))
        right.update(check_public(ps,test,grid(y['fast']),grid(y['final']),v2))
        res[uid]=dict(a=left,b=right,
                      fg=gap(grid(x['fast']),grid(y['fast'])),lg=gap(grid(x['final']),grid(y['final'])),
                      shared=len(set(p1)&set(p2)),common=len(set(v1)&set(v2)),
                      matched=sum(v1[k]==v2[k] for k in set(v1)&set(v2)),
                      new_b=len(set(v2.values())-set(v1.values())),
                      hit_a=sum(m==grid(x['final'])for m in v2.values()),
                      hit_b=sum(m==grid(y['final'])for m in v1.values()))
    assert len(res)==56
    print(json.dumps(res,ensure_ascii=True,separators=(',',':')))

scan()
