"""CPU-only controls for the new relations, including inputs made by a blind text model."""
from arc_more_coverage import here, source_paths, read_cards, _parse_arc_examples, lib, judge
from harness import arc_relations as rel
from collections import Counter
import json,sys,zipfile,hashlib,time,random
from pathlib import Path

def paired(xs,expected):
    obs=[]
    for demos,x in xs:
        st=time.monotonic()
        old=lib.solve_arc_cpu(demos,x)
        new=rel.solve_arc_cpu(demos,x)
        obs.append((old,new,1000*(time.monotonic()-st)))
    return judge(obs,expected())

def synthetic():
    rows=[json.loads(t) for t in (here/'stress_inputs.jsonl').read_text('utf8').splitlines()]
    assert len(rows)==len({r['id'] for r in rows})==120
    grids={}
    for r in rows:
        g=r.get('grid')
        if not g or len(g) not in (6,9) or any(len(row)!=len(g) or any(type(v)!=int or not 0<=v<=5 for v in row) for row in g):continue
        if len(set(sum(g,[])))<2:continue
        grids[json.dumps(g)]=g
    rng=random.Random(8798)
    counts={}
    for name in ['compress','halo','island','reflect','negative']:
        n=Counter()
        def transform(g):
            s=len(g)
            if name=='compress':
                return [[8*int(any(g[y][x] for y in range(i,i+3) for x in range(j,j+3))) for j in range(0,s,3)] for i in range(0,s,3)]
            if name in ('halo','island'):
                def pixel(y,x):
                    v=g[y][x]
                    adj=[g[a][b] for a,b in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)) if 0<=a<s and 0<=b<s]
                    if name=='halo':return 7 if not v and any(adj) else v
                    return 9 if v and not any(adj) else v
                return [[pixel(i,j) for j in range(s)] for i in range(s)]
            if name=='negative':
                return [[rng.randrange(10) for _ in row] for row in g]
            return [[v or g[i][s-j-1] for j,v in enumerate(row)] for i,row in enumerate(g)]
        for it in range(20):
            *gs,x=rng.sample(list(grids.values()),4)
            pairs=[(g,transform(g)) for g in gs]
            res=rel.more(pairs,x,175)
            n['trials']+=1
            if res:n['correct' if res['output']==transform(x) else 'wrong']+=1
            else:n['declined']+=1
        counts[name]=dict(n)
    return dict(generated=len(rows),valid_unique=len(grids),rules=counts)

def main(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='aa09d42bcff647430f95cdbcbab8146ede6d2cb08adb568fe0e1373ef71a6cbe'
    with zipfile.ZipFile(path) as z:
        extra=[x for x in map(json.loads,z.read('items.jsonl').decode('utf-8-sig').splitlines()) if x['kind']=='arc']
    test=[([(s['input'],s['output']) for s in x['meta']['examples']],x['meta']['test_input']) for x in extra]
    report=dict(synthetic=synthetic(),b2=paired(test,lambda:[x['answer'] for x in extra]))
    root=source_paths()[0];m=json.loads((here.parent/'contracts/split_manifest.json').read_text('utf8'));dev=m['splits']['dev']
    assert len(set(dev))==len(dev)==28 and set(dev).isdisjoint(m['splits']['calib']+m['splits']['locked_holdout'])
    def cards():
        for bank in dev:
            for c in read_cards(root/bank/'cards.json',m['bank_sha256'][bank]):
                if c['kind']=='arc':yield c
    obs=[_parse_arc_examples(c['prompt']) for c in cards()]
    assert len(obs)==56
    report['dev']=paired(obs,lambda:[json.loads(c['reference'].strip()) for c in cards()])
    report['sha256']=hashlib.sha256(Path(rel.__file__).read_bytes()).hexdigest()
    print(report)
    (here/'relation_coverage.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
if __name__=='__main__':main(Path(sys.argv[1]))
