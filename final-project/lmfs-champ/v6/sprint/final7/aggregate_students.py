"""Compare all five models on a common diagnostic harness. Resample whole intervention pairs."""
from pathlib import Path
import collections,json,hashlib,statistics,random
D=Path(__file__).resolve().parent
def load(n):
    report=json.loads((D/f'pr_{n}.summary.json').read_bytes())
    assert hashlib.sha256((D/f'pr_{n}.jsonl').read_bytes()).hexdigest()==report['sha']==json.loads((D/f'pr_{n}.finish.json').read_bytes())['sha']
    rows={r['id']:r for r in map(json.loads,(D/f'pr_{n}.graded.jsonl').read_bytes().splitlines())}
    assert len(rows)==96
    return report,rows
def compare(a,b,name):
    assert a.keys()==b.keys()
    x=collections.defaultdict(list)
    for k,r in a.items():
        if name not in r['obs']:continue
        assert r['group']==b[k]['group']
        x[r['group']].append(int(b[k]['obs'][name]['ok'])-int(r['obs'][name]['ok']))
    assert all(len(q)==2 for q in x.values())
    v=[sum(t)for t in x.values()]
    rng=random.Random(7114)
    means=sorted(sum(rng.choices(v,k=len(v)))for _ in range(6000))
    return dict(n=2*len(v),gained=sum(t.count(1)for t in x.values()),lost=sum(t.count(-1)for t in x.values()),delta=sum(v),paired95_counts=[means[149],means[5849]])
def main():
    tags=['vh71','z7reader','z7hreader','z7script','z7hscript']
    all_runs={k:load(k)for k in tags}
    observed={}
    for t,(r,rows) in all_runs.items():
        s=r['groups']
        evidence={m:s['all']['modes'][m]for m in ('direct','program0','prefix','facts0','fixed_full','dynamic_zoom')}
        evidence.update(tables={k:s['tables']['modes'][k]for k in ('bare','check','facts0')})
        ids=[k for k,t in rows.items()if t['would_exit']]
        evidence.update(early=len(ids),would_change=[sum(rows[i]['obs'][m]['ok']!=rows[i]['obs']['prefix']['ok']for i in ids)for m in ('fixed_full','fixed_zoom','dynamic_full','dynamic_zoom')])
        observed[t]=evidence
    pairs={}
    for a,b in [('vh71','z7reader'),('vh71','z7script'),('z7reader','z7hreader'),('z7script','z7hscript')]:
        pairs[a+'_to_'+b]={k:compare(all_runs[a][1],all_runs[b][1],k) for k in ('program0','facts0','prefix','check','bare','fixed_full','fixed_zoom','dynamic_full','dynamic_zoom')}
        print(a,b,pairs[a+'_to_'+b]['facts0'],pairs[a+'_to_'+b]['program0'])
    rr=dict(scope='Train-side diagnostics only. All 96 images are in known task families but not training inputs. Full grid checks use 72. Exact label counts. Same families of variants share one bootstrap unit. Additional answers cost requests, including those that would have been skipped live.',
        evidence=observed,comparisons=pairs,unique_exit_items=len({k for r,rows in all_runs.values()for k,t in rows.items()if t['would_exit']}))
    print('unique exit items',rr['unique_exit_items'])
    (D/'student_transfer.json').write_text(json.dumps(rr,indent=2))
if __name__=='__main__':main()
