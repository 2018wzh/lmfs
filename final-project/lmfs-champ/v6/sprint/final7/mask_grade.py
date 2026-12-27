"""Require identical overview hashes within relocation pairs. Evaluate only the student's selected region."""
import hashlib,json,collections,sys,statistics,random
from pathlib import Path
from grade_native import same
D=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(tag):
    f=D/(tag+'.jsonl');a=json.loads((D/(tag+'.finish.json')).read_bytes())
    assert a['n']==108 and a['sha']==digest(f)
    gold=D/'fine_truth.json'
    assert digest(gold)=='0d301ba15b32a03940e0e5134e27c5a7a5bc894efc3feda41e2199d86b707613'
    originals=json.loads(gold.read_bytes())
    t=list(map(json.loads,f.read_bytes().splitlines()))
    assert len(t)==len(set(x['id']for x in t))==108
    by_pair=collections.defaultdict(list)
    stats=collections.Counter()
    for x in t:
        y=originals[x['id']];by_pair[y['pair']].append(x)
        if x['action']==y['action']:stats['located']+=1
        if not x['viewed']:continue
        stats['selected']+=1
        assert x['low']['query']==x['high']['query']
        stats['different_pixels']+=int(x['distinct'])
        x0,y0,x1,y1=x['box'];p,q,u,v=y['box']
        stats['contains_print']+=int(x0<=p and y0<=q and x1>=u and y1>=v)
        for arm in ('low','high'):
            stats[arm+'_hit']+=int(same(x[arm]['value'],y['answer']))
            stats[arm+'_closed']+=int(x[arm]['status']=='closed')
        low=same(x['low']['value'],y['answer']);high=same(x['high']['value'],y['answer'])
        stats['won']+=int(high and not low);stats['lost']+=int(low and not high)
    assert len(by_pair)==54
    deltas=[]
    for pair in by_pair.values():
        assert len(pair)==2 and pair[0]['overview_sha']==pair[1]['overview_sha']
        if pair[0]['action']==pair[1]['action']:stats['same_action']+=1
        if not all(x['viewed']for x in pair):continue
        stats['pairs_viewed']+=1
        if pair[0]['action']==pair[1]['action']:assert pair[0]['low']['detail']==pair[1]['low']['detail']
        effect=0
        for arm in ('low','high'):
            hits=sum(same(x[arm]['value'],originals[x['id']]['answer'])for x in pair)
            stats[arm+'_both']+=int(hits==2)
            effect+=hits if arm=='high'else -hits
        deltas.append(effect)
    rng=random.Random(15609)
    boot=sorted(sum(rng.choices(deltas,k=len(deltas)))for _ in range(8000))if deltas else None
    rec=dict(scope='Preselected 54 synthetic pairs. Same masked overview for two different expressions. A requested crop comes from the unmasked original versus the masked control, never a different question. Count answer changes after matched selection; no result on skipped actions.',
      n=108,pairs=54,weight=a['weight'],sha=a['sha'],stats=stats,paired95_counts=[boot[199],boot[7799]]if boot else None)
    (D/(tag+'.summary.json')).write_text(json.dumps(rec,indent=2))
    print(tag,stats)
if __name__=='__main__':
    for t in sys.argv[1:]:main(t)
