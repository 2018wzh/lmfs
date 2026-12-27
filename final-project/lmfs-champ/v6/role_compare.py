"""Compare first-tile conditions on the same source frames. Training diagnosis only."""
from role_gate import *

def summarize():
    ref=json.loads((ROOT/'metadata.json').read_text('utf8'))
    status={}
    primary=None
    for file in ['rollouts','second_view']:
        data=read(ROOT/(file+'.jsonl'))
        assert len(data)==len(ref)*(22 if file=='rollouts' else 18)
        index={(x['id'],x['tiles'],x['shift']):x for x in data if not x.get('error')}
        if primary is None:primary=index
        cases=Counter()
        def vote(id,k,d=index):
            return [canonical(d[id,k,j]) for j in (0,1)]
        for ex in ref:
            ident=ex['id']
            start=ex['first'] if file=='rollouts' else (ex['first']-1+4)%9+1
            gold=ex['candidates'].index(ex['name'])
            if any((ident,str(start)+str(c),s) not in index for s in (0,1) for c in range(1,10) if c!=start):continue
            full=vote(ident,'123456789',primary)
            blind=vote(ident,'',primary)
            one=vote(ident,str(start))
            vs={c:vote(ident,str(start)+str(c)) for c in range(1,10) if c!=start}
            good=[c for c,x in vs.items() if x==[gold,gold]]
            default=5 if start!=5 else 2
            cases.update(dict(n=1,one_correct=int(one[0]==gold),center_correct=int(vs[default][0]==gold),
                center_stable=int(default in good),recoverable=int(bool(good)),stable_options=len(good),
                unique_label=int(full==[gold,gold] and gold not in blind and gold not in one and len(good)==1)))
        status[file]=cases
    (ROOT/'second_report.json').write_text(json.dumps(status,indent=2)+'\n','utf8')
    print(status)
if __name__=='__main__':summarize()
