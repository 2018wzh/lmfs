"""Test reliability against independent verified training implementations, then mutation coverage."""
from grade_aux import D,src,h,safe,ast,pp,json,statistics,SandboxPool,Counter
from harness.code_codet import filter_generated_asserts,_extract_assert_lines
from collections import defaultdict
def main():
    p=D/'case_predictions.jsonl'
    rows=list(map(json.loads,p.read_bytes().splitlines()))
    assert len(rows)==len({(x['id'],x['arm'])for x in rows})==356
    examples={k:t for k,t in src().items() if t['prefix']=='[CODE]'}
    scored=[];counts=defaultdict(Counter)
    output={}
    with SandboxPool(1)as sb:
        def evaluate(code,tests):
            assert safe(code)
            z=sb.verify_code(code,tests,1.8)
            assert len(z.get('cases',[]))==len(tests)
            return [r['passed'] for r in z['cases']]
        for uid,t in examples.items():
            code=t['target']
            a=ast.parse(code).body[0]
            assert isinstance(a,ast.FunctionDef)and [v.arg for v in a.args.args]==['xs']
            ref=t['meta']['tests']
            assert all(evaluate(code,ref))
            mutations=[]
            for expr in ['xs[:-1]','xs[1:]','xs[::-1]','sorted(xs)','list(dict.fromkeys(xs))','[abs(x) for x in xs]','[x for x in xs if x]']:
                mutant=code.replace('\n','\n    xs='+expr+'\n',1)
                if not all(evaluate(mutant,ref)):mutations.append(mutant)
            trial=[r for r in rows if r['id']==uid]
            valid={}
            for r in trial:
                mode=r['arm']
                valid[mode]=[]
                log=counts[mode];log.update(tasks=1,tokens=r.get('tokens',0),mutants=len(mutations))
                if r.get('finish')!='stop':log['unfinished']+=1;continue
                tests=_extract_assert_lines(pp.strip_markdown_fences(r['answer']))
                kept,dropped=filter_generated_asserts(tests,a.name,1,parameters=('xs',))
                log.update(raw=len(tests),accepted=len(kept))
                filtered=[]
                for case in kept:
                    expr=ast.parse(case.line).body[0].test
                    if not isinstance(expr.left,ast.Call) or len(expr.left.args)!=1:continue
                    try:x=ast.literal_eval(expr.left.args[0])
                    except (ValueError,TypeError):continue
                    if type(x)is list and len(x)<=40 and all(type(z)is int and abs(z)<=10000 for z in x):filtered.append(case.line)
                log['input_domain']+=len(filtered)
                if not filtered:continue
                good=evaluate(code,filtered)
                valid[mode]=[case for case,ok in zip(filtered,good)if ok]
                log.update(oracle_ok=sum(good),wrong_expected=len(filtered)-sum(good),any_ok=int(any(good)),clean_batch=int(all(good)))
            for mode,cases in valid.items():
                if not cases:continue
                killed=sum(not all(evaluate(m,cases))for m in mutations)
                counts[mode].update(kills=killed,discriminating=int(killed>0))
                scored.append(dict(id=uid,mode=mode,n=len(cases),killed=killed,mutants=len(mutations)))
            output[uid]=valid
    assert len(output)==89
    result=dict(scope='Training prompts for list functions. 7 input mutations per implementation. Only mutants rejected by an existing label check count. Each generated case must pass syntax, domain and implementation checks before measuring mutation detection.',sha=h(p.read_bytes()),by_arm=counts)
    (D/'case_stats.json').write_text(json.dumps(result,indent=2))
    (D/'case_power.jsonl').write_text(''.join(json.dumps(x)+'\n'for x in scored))
    (D/'case_verified.json').write_text(json.dumps(output))
    for arm,stats in counts.items():print(arm,dict(stats))
if __name__=='__main__':main()
