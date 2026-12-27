"""Report visual reading separately from solving and from the deployment token budget."""
from train_gate import *
from collections import defaultdict
import itertools
def solve(family,arr,prompt):
    if family=='angular':
        if len(arr)!=3 or arr.count(-1)!=1:raise ValueError
        return 179-sum(arr)
    if not 1<len(arr)<=10 or any(len(r)!=len(arr[0]) for r in arr):raise ValueError
    if not all(type(x)==int and 0<=x<=9 for row in arr for x in row):raise ValueError
    if family=='percent':
        if max(max(row) for row in arr)>1:raise ValueError
        return 100*sum(map(sum,arr))/(len(arr)*len(arr[0]))
    if family=='stack':return sum(map(sum,arr))
    if family=='route':
        opt=max if 'largest' in prompt else min
        def values():
            h,w=len(arr),len(arr[0])
            for path in itertools.combinations(range(h+w-2),h-1):
                i=j=0;value=arr[0][0]
                for k in range(h+w-2):
                    i+=int(k in path);j+=int(k not in path)
                    value+=arr[i][j]
                yield value
        return opt(values())
    raise KeyError
def confirm():
    tok=Tokenizer.from_file(str(V/'evidence/candidate_v5_B4E2/model/tokenizer.json'))
    inputs={r['id']:r for r in read(D/'diagrams/records.jsonl')}
    data={r['id']:r for r in read(D/'diagram_long.jsonl')}
    views={r['id']:r for r in read(D/'diagram_q4.jsonl')}
    assert len(inputs)==308 and inputs.keys()==data.keys()==views.keys()
    counts=defaultdict(Counter)
    with SandboxPool(1) as sb:
        for rid,r in inputs.items():
            name=r['meta']['family'];gold=r['meta']['answer'];x=data[rid];fact=views[rid];s=counts[name]
            assert x['image_sha256']==r['meta']['image_sha256']==fact['image_sha256']
            direct=same(x['direct']['text'].rstrip('%').strip(),gold)
            code=pp.strip_markdown_fences(x['program']['text']).strip()
            status=check_code(sb,code,tok,gold)
            s['n']+=1;s['direct']+=int(direct);s['program_under_160']+=int(not status)
            s['over_160']+=int(len(tok.encode(code,add_special_tokens=False).ids)>159)
            try:by_facts=same(solve(name,json.loads(pp.strip_markdown_fences(fact['facts'])),r['prompt']),gold)
            except (ValueError,TypeError,AttributeError,IndexError):by_facts=False
            s['facts_plus_calc']+=int(by_facts)
            s['union']+=int(direct or status is None or by_facts)
    report=dict(outcomes=counts,source='teacher_train_only',direct_stop=sum(x['direct']['reason']=='stop' for x in data.values()),
        program_stop=sum(x['program']['reason']=='stop' for x in data.values()))
    print(report)
    (D/'diagrams/long_report.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
if __name__=='__main__':confirm()
