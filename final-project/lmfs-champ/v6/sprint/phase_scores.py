"""Regenerate aggregate-only scorecard and compare like-for-like policies."""
from pathlib import Path
import json,sys,statistics,hashlib
D=Path(__file__).resolve().parent
KINDS='poem math arc cast code picture riddle'.split()
def extract(p):
    blob=json.loads(p.read_text('utf8'))
    kept={}
    for tag,r in blob['runs'].items():
        cfg=r['recipe']
        s=r['summary'];k=r['by_kind']
        assert s['total']==448 and s['independent_total']==392 and set(k)==set(KINDS)
        assert s['snapshot']=='local_bank_sha256' and s['calib_requests']==s['locked_holdout_requests']==0
        assert r['id_fingerprint']=='ceaa4cc85bc2d60a3ec656d849a4abb4ba5e0d01bb53d8504c2e6615e95b6926'
        assert all(x['count']==56 for x in k.values())
        v={i:k[i]['final_correct'] for i in KINDS}
        check=sum((15 if i in ('cast','code') else 10)*v[i] for i in KINDS)/28
        assert abs(check-s['final_points'])<1e-7
        q=cfg.get('profile')
        if q:
            assert q['nominal_budget_mib']==16384 and q['context']==8192 and q['max_sequences'] in (2,3,4)
        kept[tag]=dict(model=cfg['model'],runtime=cfg['version'],seed=cfg['seed'],arms=cfg['arms'],slot=cfg['slot'],
             questions=cfg.get('questions_in_flight',4),profile=q,score=check,hits=v,correct=sum(v.values()),
             timeouts=s['error_tag_counts'].get('TIMEOUT',0),backend_errors=s['error_tag_counts'].get('BACKEND_ERROR',0),
             http400=s['http_400_count'],empty=sum(x['empty'] for x in k.values()),
             p95_ms=round(r['primary_p95'],2),peak_mib=r['metadata']['peak_observed_gpu_mib'])
    return kept

def run(g,l,output):
    assert all(Path(n).name==n and n.endswith('.json') for n in [g,l,output])
    gen=extract(D/g);p305=extract(D/l)
    compare={}
    for key,x,a,b in [('GB',gen,'batch_b','gb_repeat'),('MA',gen,'ma_full','ma_repeat'),('MB',gen,'mb_full','mb_repeat'),
                       ('P305T',p305,'fast_arc','fast_arc_rep')]:
        rows=[x[a],x[b]]
        assert {r['seed'] for r in rows}=={6101,6102} and len({r['model'] for r in rows})==1
        assert all(r['questions']==4 and not r['profile'] and r['arms']=='arc,parallel,picture' for r in rows)
        assert all(not r[n] for r in rows for n in ('timeouts','backend_errors','http400','empty'))
        compare[key]=dict(tags=[a,b],mean=statistics.mean(r['score'] for r in rows))
    res=dict(scope='Frozen local Dev 28, seven categories only. Separate runs, no post-hoc per-question routing.',
             inputs={n:hashlib.sha256((D/n).read_bytes()).hexdigest() for n in (g,l)},two_seed=compare,
             target5090=gen,l40=p305)
    with (D/output).open('x',encoding='utf8') as fp:json.dump(res,fp,indent=2)
    print({k:round(v['mean'],3) for k,v in compare.items()})
if __name__=='__main__':run(*sys.argv[1:])
