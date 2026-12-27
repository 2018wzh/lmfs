"""Would an uncalled branch obtain a different or correct number?
All 160 synthetic inputs are committed in advance. Evaluate observable support
and alternate availability separately from the fixed production selector.
"""
from pathlib import Path
import sys,json,hashlib,statistics,collections
from decimal import Decimal
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'matrix72'))
from contracts import prompt_protocol as pp
from harness import math_guard,math_fusion,exact_check,sandbox
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def equal(x,y):
    try:return bool(x)and Decimal(str(x))==Decimal(str(y))
    except ArithmeticError:return False
def load(path):return list(map(json.loads,path.read_bytes().splitlines()))
def rows(p,teacher):
    if teacher:
        out=collections.defaultdict(dict)
        for r in load(p):
            assert 'error'not in r and r['image_sha'][:24]==r['id']
            out[r['id']][r['index']]=r
        for k,t in out.items():
            assert set(t)==set(range(5))
            yield k,t[0],[t[1],t[2]],dict(fixed_full=[t[3],t[4]])
    else:
        for r in load(p):
            key=r['id'];assert r['direct']['image_sha'][:24]==key
            branches={}
            for tag,limits in [('fixed',[160,160]),('dynamic',r['dynamic'])]:
                for view in ['full','zoom']:
                    q=view if r['zoom'] else 'full'
                    branches[tag+'_'+view]=[r['branches'][f'2_{limits[0]}_{q}'],r['branches'][f'3_{limits[1]}_full']]
            yield key,r['direct'],r['early'],branches
def grade(s,label):
    p=D/(label+'.jsonl')
    goldp=D/'early_truth.json'
    assert digest(goldp)=='4b33b67abd62bb09918a552538d8b6f3a86b94a9ba671fca6c561bb7e8e6cc30'
    truth=json.loads(goldp.read_bytes())
    output=[];seen=set()
    for key,first,programs,alternates in rows(p,label=='teacher_early'):
        assert key not in seen;seen.add(key)
        memo={}
        def compute(r):
            code=pp.strip_markdown_fences(r.get('text')or'').strip()
            if r.get('finish')!='stop'or not code or sandbox.check_ast_compliance(code):return '',None
            if code not in memo:
                z=s.eval_math_calc(code,timeout_s=1.)
                val=z.get('result')if z.get('status')=='done'else None
                exact=exact_check.exact_integer(code,val)
                memo[code]=math_guard.calc_numeric(val if exact is None else exact)
            return memo[code],math_fusion.canonical_ast_signature(code)
        row=truth[key];fast=math_guard.strict_numeric(first['text'])
        p0,p1=map(compute,programs)
        agree=bool(fast)and equal(p0[0],fast)and equal(p1[0],fast)
        exit_ok=agree and p0[1]!=p1[1]
        hit=equal(fast,row['value'])
        record=dict(key=key,kind=row['kind'],direct=hit,first_program=equal(p0[0],row['value']),agree=agree,eligible=exit_ok,
                alternatives={})
        for name,pair in alternates.items():
            votes=[compute(r)[0]for r in pair]
            record['alternatives'][name]=dict(any_correct=any(equal(v,row['value'])for v in votes),
                    any_dissent=any(bool(v)and not equal(v,fast)for v in votes),tokens=sum(r['tokens'] for r in pair))
        output.append(record)
    assert seen==set(truth)and len(output)==160
    report={}
    for family in ['all']+sorted(set(x['kind']for x in output)):
        group=[x for x in output if family=='all'or x['kind']==family]
        early=[x for x in group if x['eligible']]
        report[family]=dict(n=len(group),direct=sum(x['direct']for x in group),program=sum(x['first_program']for x in group),
            all_agree=sum(x['agree']for x in group),eligible=len(early),mistakes=sum(not x['direct']for x in early),
            shadows={arm:dict(cost_tokens=sum(x['alternatives'][arm]['tokens']for x in early),
                correct_despite_wrong_agreement=sum(not x['direct']and x['alternatives'][arm]['any_correct']for x in early),
                dissent=sum(x['alternatives'][arm]['any_dissent']for x in early)) for arm in group[0]['alternatives']})
    result=dict(scope='Fresh simple diagnostic drawings. Three-way exact agreement, two distinct program ASTs. Offline content eligibility only. Teacher and student prompts differ. Later answers are never allowed to overwrite a live decision.',sha=digest(p),results=report)
    print(label,report['all'])
    (D/(label+'.early.json')).write_text(json.dumps(result,indent=2))
    (D/(label+'.cases.jsonl')).write_text(''.join(json.dumps(t)+'\n'for t in output))
if __name__=='__main__':
    with sandbox.SandboxPool(1)as sb:
        for name in sys.argv[1:]:grade(sb,name)
