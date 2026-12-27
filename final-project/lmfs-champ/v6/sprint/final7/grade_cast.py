"""Within-item comparisons for the 32 authorized two-tile images. No grading inputs in the probe."""
from grade_aux import D,h,src,statistics,json
import math
from collections import Counter,defaultdict
def temper(p):
    xs=[float(x)**(1/2.394996992501495)for x in p]
    return [x/sum(xs)for x in xs]
def main():
    refs=src()
    rows=list(map(json.loads,(D/'cast_preds.jsonl').read_bytes().splitlines()))
    assert len(rows)==len({(x['id'],x['mode'],x['shift'],x['reverse'])for x in rows})==576
    groups=defaultdict(dict)
    coverage=Counter(o.get('covered')for o in rows)
    for r in rows:
        t=refs[r['id']]
        assert t['kind']=='cast'and len(t['meta']['visible_tiles'])==2 and t['meta']['split']=='train'
        if r.get('covered')!=9 or r['mass']<=0:continue
        groups[r['id']][r['mode'],r['shift'],r['reverse']]=temper(r['score'])
    out={}
    options=[('full','original',False,False),('neutral','neutral',False,False),('tile','enlarged',False,False),
             ('debias','original',True,False),('debias_tile','enlarged',True,False),('all_orders','original',False,True)]
    results=defaultdict(dict)
    for name,view,subtract,reverse in options:
        for uid,table in groups.items():
            if len(table)!=18:continue
            votes=[]
            for order in ([False,True] if reverse else [False]):
                for shift in (0,3,6):
                    p=table[view,shift,order]
                    if subtract:
                        blank=table['neutral',shift,order]
                        q=[a/max(1.e-12,b)**.25 for a,b in zip(p,blank)]
                        p=[x/sum(q)for x in q]
                    votes.append(p)
            scores=[sum(v)for v in zip(*votes)]
            results[name][uid]=max(range(9),key=scores.__getitem__)
    gold={k:ord(refs[k]['target'])-65 for k in groups}
    for label,a in results.items():
        b=results['full']
        out[label]=dict(n=len(a),hit=sum(v==gold[k]for k,v in a.items()),diff=sum(v!=b[k]for k,v in a.items()),
            won=sum(v==gold[k]!=b[k]for k,v in a.items()),lost=sum(v!=gold[k]==b[k]for k,v in a.items()))
    stats=dict(scope='Wesnoth training only. Exactly two visible tiles. Always map choices back to canonical indices. Require full A-I top-20 coverage.',coverage=coverage,results=out,
               sha=h((D/'cast_preds.jsonl').read_bytes()))
    print(coverage,out)
    (D/'cast_stats.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
