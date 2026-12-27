"""Paired Dev 28 scores. Snapshot digests, inclusion and point accounting are enforced."""
from pathlib import Path
from collections import Counter,defaultdict
import json,random,sys,math,statistics,hashlib
WEIGHTS={'arc':10,'picture':10,'riddle':10,'poem':10,'math':10,'code':15,'cast':15}
def read(d,manifest):
    d=Path(d)/'dev28'
    s=json.loads((d/'dev_v41_summary.json').read_text())
    assert s['snapshot']=='local_bank_sha256' and s['total']==448 and not s['calib_requests'] and not s['locked_holdout_requests']
    r=json.loads((d/'dev_v41_run.json').read_text())
    assert r['split']=='dev' and r['use_w7c_guards'] and r['enable_arc_cpu_solver']
    rows=[json.loads(l) for l in (d/'dev_v41_details.jsonl').read_text().splitlines()]
    data={i['id']:i for i in rows}
    expected={f'bank-{b}-{j:02d}' for b in manifest['splits']['dev'] for j in range(1,17)}
    assert len(rows)==len(data)==448 and set(data)==expected
    assert Counter(t['kind'] for t in data.values())==dict.fromkeys([*WEIGHTS,'object'],56)
    result={i:(t['kind'],int(t['final_grade']=='correct')) for i,t in data.items() if t['kind']!='object'}
    assert math.isclose(sum(WEIGHTS[k]*v for k,v in result.values())/28,s['final_points'])
    return result,{k:s[k] for k in ('final_points','final_p95_ms','review','output_flags','http_400_count')}, {k:r[k] for k in ('max_model_len','concurrency','prompt_protocol_version','chat_template_hash','vllm_version','dtype')}
def compare(base,cand):
    m=json.load(open('contracts/split_manifest.json'))
    assert len(set(m['splits']['dev']))==28 and set(m['splits']['dev']).isdisjoint(m['splits']['calib']+m['splits']['locked_holdout'])
    for b in m['splits']['dev']:
        p=Path('benchmark/banks')/b/'cards.json'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==m['bank_sha256'][b]
    x,s0,c0=read(base,m)
    y,s1,c1=read(cand,m)
    assert c0==c1 and set(x)==set(y)
    banks=defaultdict(int)
    report={k:Counter() for k in WEIGHTS}
    for i,(k,a) in x.items():
        kind,b=y[i]; assert k==kind
        banks[i.split('-')[1]]+=WEIGHTS[k]*(b-a)
        report[k].update(dict(a=a,b=b,gained=int(a<b),lost=int(a>b)))
    values=list(banks.values())
    assert len(values)==28
    rng=random.Random(12123)
    sims=sorted(sum(rng.choices(values,k=28))/28 for _ in range(10000))
    return dict(snapshot='local_bank_sha256',a=base,b=cand,original=s0,candidate=s1,settings=c0,
        delta=statistics.mean(values),cluster_95=[sims[249],sims[9749]],
        improved=sum(i>0 for i in values),tied=values.count(0),declined=sum(i<0 for i in values),by_kind=report)
if __name__=='__main__':
    print(json.dumps(compare(*sys.argv[1:]),indent=2))
