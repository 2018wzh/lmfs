"""Gate short training-side teacher programs against independently computed exact geometry labels."""
from pathlib import Path
from collections import Counter
import ast, json, math, sys, hashlib
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
V=D.parent/'v5'
sys.path.insert(0,str(D.parent))
from harness.sandbox import SandboxPool,check_ast_compliance
from contracts.prompt_protocol import strip_markdown_fences
def lines(path):
    return list(map(json.loads,path.read_text('utf8').splitlines()))
def main():
    src=V/'geometry/train.jsonl'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((src.parent/'manifest.json').read_text('utf8'))['train']['sha256']
    tasks={r['id']:r for r in lines(src) if r['prefix']=='[CALC]'}
    assert len(tasks)==307 and all(r['meta']['split']=='train' for r in tasks.values())
    tok=Tokenizer.from_file(str(V/'evidence/candidate_v5_B4E2/model/tokenizer.json'))
    existing={r['id']:r['code'] for r in lines(V/'vision_results/math_codes.jsonl')}
    answers={r['id']:r for r in lines(D/'calc_a.jsonl')}
    assert tasks.keys()==answers.keys()
    stats=Counter()
    accepted=[]
    with SandboxPool(1) as sb:
        for rid,task in tasks.items():
            r=answers[rid]
            assert r['image_sha256']==task['meta']['image_sha256']
            s=strip_markdown_fences(r.get('text') or '').strip()
            if r.get('finish')!='stop' or not s or check_ast_compliance(s):
                stats['incomplete_or_invalid']+=1;continue
            tree=ast.parse(s)
            if any(isinstance(t,(ast.While,ast.Try,ast.ClassDef,ast.With)) or isinstance(t,ast.Name) and t.id.startswith('_') for t in ast.walk(tree)):
                stats['unsupported']+=1;continue
            z=sb.eval_math_calc(s,1.5)
            try: ok=z['status']=='done' and math.isclose(float(z['result']),float(task['meta']['answer']),rel_tol=1e-7,abs_tol=1e-7)
            except (KeyError,ValueError,TypeError):ok=False
            if not ok:
                stats['incorrect' if z['status']=='done' else 'exec_error']+=1;continue
            if not any(isinstance(t,(ast.BinOp,ast.Call,ast.Compare,ast.comprehension)) for t in ast.walk(tree)):
                stats['constant_only']+=1;continue
            n=len(tok.encode(s,add_special_tokens=False).ids)+1
            if n>160:
                stats['over_160']+=1;continue
            stats['eligible']+=1
            accepted.append(dict(id=rid,code=s,tokens=n,previously_verified=rid in existing))
    summary=dict(source=len(tasks),outcomes=stats,new_for_teacher=sum(not r['previously_verified'] for r in accepted),
                 note='Training only. Numerical execution does not establish generality or program independence.')
    assert sum(stats.values())==len(tasks)
    (D/'calc_accepted.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in accepted),'utf8')
    (D/'calc_audit.json').write_text(json.dumps(summary,indent=2)+'\n','utf8')
    print(summary)
if __name__=='__main__':main()
