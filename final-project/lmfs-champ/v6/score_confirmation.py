"""Grade post-selection internal checks locally without modifying previous reports."""
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
import hashlib, json, re, sys

D=Path(__file__).resolve().parent
V=D.parent/'v5'
R=V/'review7'
sys.path.insert(0,str(D/'engine'))
from contracts import prompt_protocol as pp
from harness.sandbox import SandboxPool

def load(f):
    return [json.loads(line) for line in f.read_text('utf8').splitlines() if line.strip()]

def grade(k,ref,text,pool):
    if not text:return False
    if k=='code':
        tests=ref['tests']
        result=pool.verify_code(pp.strip_markdown_fences(text),tests)
        return result['status']=='done' and result['passed']==len(tests)>0
    if k=='arc':
        try:return pp.compact_to_grid(text)==pp.compact_to_grid(ref['target'])
        except ValueError:return False
    if k=='poem':return pp.strip_non_cjk(text)==ref['target']
    if k=='math':
        try:return Decimal(text)==Decimal(ref['target'])
        except InvalidOperation:return False
    return text.strip('。!！.,，')==ref['target']

def run(tag):
    assert re.fullmatch('[a-z0-9_]+',tag)
    assert hashlib.sha256((R/'questions.jsonl').read_bytes()).hexdigest()=='c775a3c44974903c75f47ebbba321dad51f1bc7b8cb2174796843dad94fa3aaa'
    assert hashlib.sha256((R/'answers.json').read_bytes()).hexdigest()=='46529f4c4256e1959dcc9860fdadbd223fa51a051cfc8ab517fcecff36f6b305'
    kinds={q['id']:q['kind'] for q in load(R/'questions.jsonl')}
    refs=json.loads((R/'answers.json').read_text('utf8'))
    assert len(kinds)==70 and kinds.keys()==refs.keys()
    ids={i for i,k in kinds.items() if k!='poem' or not tag.startswith('p305')}
    evidence=V/'evidence/review7'
    lock=json.loads((evidence/'frozen.json').read_text('utf8'))
    assert lock['candidate']['folder']=='b4_run/e2' and lock['reference']['folder']=='arc_only'
    out=D/'evidence'/tag
    files={'A3':evidence/'reference.jsonl','B4E2':evidence/'candidate.jsonl'}
    if tag!='controls':files[tag]=out/'confirm.jsonl'
    scores={}
    with SandboxPool(1) as pool:
        for model,path in files.items():
            rows=load(path)
            assert len(rows)==len(set(r['id'] for r in rows))
            if model==tag:assert all(r['model']==tag for r in rows) and len(rows)==len(ids)
            rows=[r for r in rows if r['id'] in ids]
            assert {r['id'] for r in rows}==ids and all(r['kind']==kinds[r['id']] for r in rows)
            per={k:0 for k in sorted({kinds[i] for i in ids})}
            for r in rows:per[r['kind']]+=int(grade(r['kind'],refs[r['id']],r['text'],pool))
            scores[model]=dict(n=len(ids),correct=sum(per.values()),by_kind=per,source=hashlib.sha256(path.read_bytes()).hexdigest())
            print(model,len(rows),sum(per.values()),per)
    if tag=='controls':
        expected=json.loads((R/'scores.json').read_text())
        assert Counter(scores['A3']['by_kind'])==Counter(expected['evidence/review7/reference'])
        assert Counter(scores['B4E2']['by_kind'])==Counter(expected['evidence/review7/candidate'])
        return
    with (out/'confirmation_scores.json').open('x',encoding='utf8') as f:
        json.dump(dict(tag=tag,scope='existing internal diagnostics with single direct generation; no blind status',
                       excluded_poems=tag.startswith('p305'),scores=scores),f,indent=2)

if __name__=='__main__':run(sys.argv[1])
