"""Audit answers, scripts and exact transcription against the private synthetic generator."""
import sys,os,ast,collections,math,statistics,json
from hashlib import sha256
from decimal import Decimal
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'matrix72'))
from harness.sandbox import SandboxPool,check_ast_compliance
from contracts import prompt_protocol as pp
def load(p):return list(map(json.loads,p.read_bytes().splitlines()))
def digest(p):return sha256(p.read_bytes()).hexdigest()
def solve(r,m):
    if not isinstance(m,list) or not 1<=len(m)<=20:raise ValueError('height')
    if not all(isinstance(t,list)and len(t)==len(m[0]) and 1<=len(t)<=20 and all(type(v)is int and 0<=v<100 for v in t) for t in m):raise ValueError('cells')
    if r['kind']=='border' and any(x>1 for t in m for x in t):raise ValueError('invalid binary')
    op=max if r['large']else min
    if r['kind']=='rows':return sum(map(op,m))
    if r['kind']=='path':
        rows=[]
        for i,a in enumerate(m):
            z=[]
            for j,x in enumerate(a):z.append(x+op((rows[j:j+1]+z[-1:]) or [0]))
            rows=z
        return z[-1]
    assert r['kind']in ('border','surface')
    faces=sum(int(v>0)for row in m for v in row)if r['kind']=='surface'else 0
    for direction in (m,zip(*m)):
        for row in direction:faces+=sum(abs(x-y) for x,y in zip([0,*row],[*row,0]))
    return faces
def evaluate(r,o,pool):
    status=o.get('finish','error');text=o.get('answer','').strip()
    if status!='stop':return status,None,None
    if not text:return 'empty',None,None
    try:
        if o['arm']=='facts':
            a=json.loads(text)
            return 'parsed',solve(r,a),a==r['cells']
        if o['arm']=='answer':
            v=Decimal(text)
            if v.is_finite():return 'parsed',v,None
            return 'nonfinite',None,None
        assert o['arm']=='program'
        src=pp.strip_markdown_fences(text).strip()
        if not src or check_ast_compliance(src):return 'check_failed',None,None
        body=list(ast.walk(ast.parse(src)))
        if any(isinstance(n,(ast.Import,ast.ImportFrom,ast.While,ast.With,ast.Try,ast.ClassDef)) or isinstance(n,ast.Name)and n.id.startswith('_')for n in body):
            return 'restricted',None,None
        if not any(isinstance(n,(ast.BinOp,ast.Call)) for n in body):return 'constant',None,None
        grids=[]
        for n in body:
            if isinstance(n,ast.List)and n.elts and all(isinstance(x,ast.List) for x in n.elts):
                try:grids.append(ast.literal_eval(n))
                except (ValueError,SyntaxError):pass
        fact=any(a==r['cells']for a in grids)if grids else None
        z=pool.eval_math_calc(src,timeout_s=1.)
        if z.get('status')!='done':return 'execution',None,fact
        v=Decimal(str(z['result']))
        if v.is_finite():return 'parsed',v,fact
        return 'nonfinite',None,fact
    except (TypeError,ArithmeticError,ValueError,SyntaxError,IndexError,KeyError,RecursionError):return 'malformed',None,None
def stats(rows):
    groups=collections.defaultdict(list)
    for x in rows:groups[x['group']].append(x)
    assert all(len(g)==2 for g in groups.values())
    def avg(field):return round(statistics.mean(o[field] for o in rows),3)
    return dict(n=len(rows),valid=sum(x['valid']for x in rows),hit=sum(x['hit']for x in rows),
        pairs=len(groups),both=sum(all(o['hit']for o in g)for g in groups.values()),
        mean_tokens=avg('tokens'),mean_ms=avg('ms'),mean_reported_thinking=avg('thinking'),
        finish=collections.Counter(o['status']for o in rows),
        exact_facts=sum(x['exact']is True for x in rows),
        correct_after_wrong_facts=sum(x['exact']is False and x['hit']for x in rows),
        exact_but_failed=sum(x['exact']is True and not x['hit']for x in rows))
def run():
    m=json.loads((D/'grids/manifest.json').read_bytes())
    truth=D/'grids/truth.jsonl';admitted=D/'grids/admitted.jsonl'
    assert digest(truth)==m['truth'] and digest(admitted)==m['eligible']
    ref={r['id']:r for r in load(truth)}
    approved={r['id']:r for r in load(admitted)}
    p=D/'grid_out.jsonl'
    out=load(p)
    assert len(out)==len({(o['id'],o['arm'],o['budget'])for o in out})==5*len(ref)==1280
    groups=collections.defaultdict(list)
    groups_by_type=collections.defaultdict(list)
    with SandboxPool(1)as sb:
        for o in out:
            r=ref[o['id']];a=approved[r['id']]
            assert a['meta']['split']=='train'and o['sha']==a['meta']['image_sha256']
            assert solve(r,r['cells'])==r['answer']==a['meta']['answer']
            key=o['arm']+str(o['budget'])
            status,v,facts=evaluate(r,o,sb)
            x=dict(id=r['id'],arm=key,kind=r['kind'],group=r['group'],status=status,exact=facts,
                   hit=v is not None and v==r['answer'],valid=v is not None,tokens=o.get('tokens',0),ms=o['wall_ms'],thinking=o.get('reported_thinking')or 0)
            groups[key].append(x)
            groups_by_type[r['kind']+'_'+key].append(x)
    assert len(groups)==5 and all(len(t)==256 for t in groups.values())
    r=dict(scope='Independent synthetic training pool. Only stopped, validated outputs count. Missing reasoning usage counted as zero.',
           out_sha=digest(p),input_sha=m['sha'],truth_sha=m['truth'],summary={k:stats(t)for k,t in groups.items()},
           family={k:stats(t)for k,t in groups_by_type.items()})
    (D/'teacher_grades.jsonl').write_text(''.join(json.dumps(x)+'\n'for g in groups.values()for x in g))
    (D/'teacher_stats.json').write_text(json.dumps(r,indent=2))
    for k,t in r['summary'].items():print(k,t)
if __name__=='__main__':run()
