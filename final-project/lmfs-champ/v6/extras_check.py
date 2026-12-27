"""Audit train-side proposals only. Diagnostic outputs here are excluded from the inference artifact."""
from train_gate import read,D,V,pp
from collections import Counter
from harness.code_codet import extract_func_signature,filter_generated_asserts
from harness.sandbox import SandboxPool,check_ast_compliance
import ast,json,re
def norm(value):
    return re.sub(r'[\s。，、：:！!？?.,*]','',value or '').strip()
def check():
    orig={r['id']:r for r in read(V/'train.jsonl') if r['kind']=='riddle'}
    pics={r['id']:r for r in read(V/'pictures/train.jsonl') if r['prefix']=='[PICTURE]'}
    code={r['id']:r for src in ('q4_text','replay') for r in read(V/src/'train.jsonl') if r['prefix']=='[CODE]'}
    stats={'riddle':Counter(),'picture':Counter(),'code':Counter()}
    saved=[]
    for path,base in [('riddle_twin',orig),('picture_reason',pics),('code_boundary',code)]:
        jobs=read(D/(path+'.jsonl'))
        assert len(jobs)==len(base) and {r['id'] for r in jobs}==base.keys()
    for j in read(D/'riddle_twin.jsonl'):
        gold=norm(orig[j['id']]['target'])
        s=stats['riddle']
        s['n']+=1
        direct=norm(j.get('direct'))==gold
        alt=norm(j.get('third'))==gold
        s['direct']+=int(direct);s['alt']+=int(alt)
        s['union']+=int(direct or alt)
        p=j.get('candidate','')
        s['paraphrase_recovered']+=int(8<=len(p)<=125 and gold not in norm(p) and norm(j.get('second'))==gold)
    for j in read(D/'picture_reason.jsonl'):
        r=pics[j['id']]
        assert r['meta']['image_sha256']==j['image_sha256']
        g=norm(r['target'])
        s=stats['picture'];s['n']+=1
        x=norm(j.get('guess'))==g
        y=norm(j.get('guess2'))==g
        s['clue_then_answer']+=int(x)
        s['direct']+=int(y)
        s['only_clue']+=int(x and not y)
        s['consistent']+=int(x and y and j.get('recheck')=='A' and g not in norm(j.get('clues','')))
    with SandboxPool(1) as sb:
        s=stats['code']
        for j in read(D/'code_boundary.jsonl'):
            r=code[j['id']]
            assert r['meta']['split']=='train'
            s['n']+=1
            sign=extract_func_signature(r['prompt'])
            if not sign:continue
            src=pp.strip_markdown_fences(j.get('plain') or '').strip()
            if not src or check_ast_compliance(src):continue
            tree=ast.parse(src)
            if any(not isinstance(n,(ast.FunctionDef,ast.Import,ast.ImportFrom)) for n in tree.body):continue
            probes=r['meta']['tests']
            result=sb.verify_code(src,probes)
            if result['status']!='done' or result['passed']!=len(probes):continue
            s['passes_training_tests']+=1
            tests,_=filter_generated_asserts((j.get('tests') or '').splitlines(),*sign)
            tests=list(dict.fromkeys(t.line for t in tests if t.line not in probes))
            if not tests:continue
            s['asserts']+=len(tests)
            keep=[]
            for t in tests:
                if all(sb.verify_code(program,[t],1.0).get('passed')==1 for program in (r['target'],src)):
                    keep.append(t)
            s['confirmed_asserts']+=len(keep)
            if len(keep)>=2:
                s['tasks_with_2plus']+=1
                saved.append(dict(id=j['id'],tests=keep,source='training_only'))
    print(stats)
    (D/'extras_report.json').write_text(json.dumps(stats,indent=2)+'\n','utf8')
    (D/'verified_asserts.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in saved),'utf8')
if __name__=='__main__':check()
