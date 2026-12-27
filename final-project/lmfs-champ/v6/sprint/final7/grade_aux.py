"""Grade the admitted, in-distribution teaching pool. Never train or score against a bank."""
from pathlib import Path
from collections import Counter,defaultdict
import json,re,statistics,sys,ast,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'matrix72'))
from harness.sandbox import SandboxPool,check_ast_compliance
from contracts import prompt_protocol as pp
h=lambda b:hashlib.sha256(b).hexdigest()
ref=D.parent/'teaching_pair/qwen4/train.jsonl'
def src():
    raw=ref.read_bytes()
    assert h(raw)=='54de7be6938eca26dee3d1a4b18b9c19ad5ce8d098087ce604eaa2d2fb9b34e7'
    rr={h(r['id'].encode()):r for r in map(json.loads,raw.splitlines())}
    p=D/'aux_prompts.json'
    assert h(p.read_bytes())=='9dc4c08a0e2bb2202dd862d72e45c572a9f140f41813c53ea71ebf945431b26e'
    out={}
    for t in json.loads(p.read_bytes()):
        r=rr[t['id']]
        assert r['meta']['split']=='train'and r['prompt'].partition('\n')[2]==t['prompt'] and r['prefix'][1:-1]==t['task']
        if t['task']=='CAST':assert t['im']==r['meta']['image_sha256']and len(r['meta']['visible_tiles'])==2
        out[t['id']]=r
    return out
def arc(full):
    pattern=r'(?:输入：|INPUT:)\s*([0-9]+(?:\n[0-9]+)*)\s*(?:输出：|OUTPUT:)\s*([0-9]+(?:\n[0-9]+)*)'
    grid=pp.compact_to_grid
    demo=[(grid(x),grid(y))for x,y in re.findall(pattern,full['prompt'])]
    test=grid(re.search(r'(?:测试输入：|--Test Input--)\s*([0-9]+(?:\n[0-9]+)*)',full['prompt'])[1])
    assert len(demo)==full['meta'].get('n_train_pairs',len(demo))and len(demo)==len(re.findall(r'(?:示例 \d+：|--Example \d+--)',full['prompt']))and len(demo)>0
    return demo,test
def safe(s):
    if not s or len(s)>8192 or check_ast_compliance(s):return False
    try:
        nodes=list(ast.walk(ast.parse(s)))
        return len(nodes)<2000 and not any(isinstance(n,ast.Name)and n.id.startswith('__')for n in nodes)
    except Exception:return False
def targets(refs,pool):
    data={}
    for k,r in refs.items():
        assert r['meta']['split']=='train'
        if r['prefix']=='[PROGRAM]':
            examples,test=arc(r)
            assert safe(r['target'])
            z=pool.run_arc_program(r['target'],examples,test,1.5)
            if z['status']=='done'and z['passed']==len(examples):data[k]=(examples,test,z['test_output'])
        elif r['prefix']=='[CODE]':
            tests=r['meta']['tests']
            assert safe(r['target'])and tests
            z=pool.verify_code(r['target'],tests,1.5)
            if z.get('passed')==len(tests):data[k]=tests
        else:data[k]=r['target'].strip()
    return data
def grade(r,v,label,pool):
    if r.get('finish')!='stop':return r.get('finish','error')
    s=r['answer'].strip();task=r['task']
    if not s:return 'empty'
    if task in ('PROGRAM','CODE'):
        body=pp.strip_markdown_fences(s).strip()
        if not safe(body):return 'static_reject'
        if task=='CODE':
            sig=lambda b:next((t.name,[x.arg for x in t.args.args]) for t in ast.parse(b).body if isinstance(t,ast.FunctionDef))
            try:
                fn,params=sig(v['target'])
                if not any(isinstance(t,ast.FunctionDef)and t.name==fn and [a.arg for a in t.args.args]==params for t in ast.parse(body).body):return 'signature'
            except (StopIteration,SyntaxError):return 'signature'
            z=pool.verify_code(body,label,1.5)
            if z.get('passed')==len(label):return 'hit'
            return 'tests_failed' if z.get('status')=='done' else 'run_failed'
        examples,test,y=label
        z=pool.run_arc_program(body,examples,test,1.5)
        if z.get('status')!='done' or z.get('passed')!=len(examples):return 'examples_failed'
        return 'hit' if z['test_output']==y else 'unseen_failed'
    if task=='GRID':
        try:return 'hit'if pp.compact_to_grid(s)==pp.compact_to_grid(label)else 'mismatch'
        except (ValueError,TypeError,IndexError):return 'malformed'
    if task=='CAST'and not re.fullmatch('[A-I]',s):return 'malformed'
    return 'hit' if s==label else 'mismatch'
def main():
    refs=src()
    with SandboxPool(1)as pool:
        labels=targets(refs,pool)
        print('reference checks',len(labels),len(refs),Counter(v['prefix'] for k,v in refs.items()if k not in labels))
        if '--check' in sys.argv:return
        p=D/'aux_predictions.jsonl'
        outputs=list(map(json.loads,p.read_bytes().splitlines()))
        assert len(outputs)==len({(o['id'],o['arm'])for o in outputs})==3*len(refs)
        groups=defaultdict(list);scored=[]
        for o in outputs:
            key=o['id'];r=refs[key]
            assert r['prefix'][1:-1]==o['task'] and o['arm']in ('think','plain','guide')
            result=grade(o,r,labels[key],pool) if key in labels else 'unverified_reference'
            x=dict(id=key,status=result,tokens=o.get('tokens',0),thinking=o.get('reported_thinking')or 0,ms=o['ms'],arm=o['arm'],task=o['task'])
            groups[x['task'],x['arm']].append(x)
            scored.append(x)
    stats={}
    for (task,arm),rows in sorted(groups.items()):
        counts=Counter(r['status']for r in rows)
        stats[task+'_'+arm]=dict(n=len(rows),checked=len(rows)-counts['unverified_reference'],hit=counts['hit'],counts=counts,
             mean_tokens=round(statistics.mean(t['tokens']for t in rows),2),mean_reported=round(statistics.mean(t['thinking']for t in rows),2),
             mean_ms=round(statistics.mean(t['ms']for t in rows),2))
    report=dict(scope='Training items only. Program demonstrations and local test labels from validated training solutions. Exact string comparisons for short answers. Cast training images are Wesnoth with two exposed tiles.',results=stats,sha=h(p.read_bytes()))
    (D/'aux_stats.json').write_text(json.dumps(report,indent=2))
    (D/'aux_grades.jsonl').write_text(''.join(json.dumps(x)+'\n'for x in scored))
    print({k:(v['hit'],v['checked'])for k,v in stats.items()})
if __name__=='__main__':main()
