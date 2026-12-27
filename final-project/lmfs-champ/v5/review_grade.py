"""Local only. The inference machine never sees target strings or test assertions."""
from pool import *
from harness.sandbox import SandboxPool
from decimal import Decimal,InvalidOperation
out=HERE/'review7'
questions={q['id']:q for q in load(out/'questions.jsonl')}
answers=json.loads((out/'answers.json').read_text('utf8'))
def grade(q,ref,x,sb):
    k=q['kind'];target=ref['target']
    if not x:return False
    if k=='code':
        tests=ref['tests']
        result=sb.verify_code(pp.strip_markdown_fences(x),tests)
        return result['status']=='done' and result['passed']==len(tests)>0
    if k=='arc':
        try:return pp.compact_to_grid(x)==pp.compact_to_grid(target)
        except ValueError:return False
    if k=='poem':return pp.strip_non_cjk(x)==target
    if k=='math':
        try:return Decimal(x)==Decimal(target)
        except InvalidOperation:return False
    return x.strip('。!！.,，')==target
scores={}
with SandboxPool(1) as sb:
    for name in sys.argv[1:]:
        rows=load(HERE/(name+'.jsonl'))
        assert len(rows)==70 and {r['id'] for r in rows}==answers.keys()==questions.keys()
        scores[name]=dict(Counter(r['kind'] for r in rows if grade(questions[r['id']],answers[r['id']],r['text'],sb)))
        print(name,scores[name],sum(scores[name].values()))
(out/'scores.json').write_text(json.dumps(scores,indent=2))
