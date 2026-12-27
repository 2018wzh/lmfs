"""Score the two-order teacher proposals with the locked train-side strings only."""
from pathlib import Path
from collections import Counter
import json,re,hashlib
D=Path(__file__).resolve().parent
V=D.parents[1]/'v5'
read=lambda p:list(map(json.loads,p.read_text('utf8').splitlines()))
def norm(v):return re.sub(r'[\s。，、：:！!？?.,*]','',v)
data=read(D/'teacher_duels.jsonl')
assert len(data)==len({r['id'] for r in data})
results={}
for kind,fp,k1,k2 in [('picture','picture_reason.jsonl','guess2','guess'),('riddle','riddle_twin.jsonl','direct','third')]:
    src=(V/'pictures/train.jsonl') if kind=='picture' else V/'train.jsonl'
    frozen={'riddle':'d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301',
            'picture':'6c2e512c87611b402c35fa411fb76e7ce769419c4e4cf7f2aaaad9a0460b98ae'}
    assert hashlib.sha256(src.read_bytes()).hexdigest()==frozen[kind]
    keys={x['id']:x for x in read(src) if x['prefix']=='['+kind.upper()+']'}
    opt={x['id']:x for x in read(D.parent/fp) if all(0<len(x.get(k,''))<=35 for k in (k1,k2)) and x[k1]!=x[k2]}
    observed={x['id']:x for x in data if x['kind']==kind}
    assert opt.keys()==observed.keys() and all(i in keys for i in observed)
    # The V5 riddle training manifest predates per-row split metadata.
    if kind=='picture':assert all(t['meta']['split']=='train' for t in keys.values())
    else:assert len(keys)==426 and all('split' not in t['meta'] for t in keys.values())
    counts=Counter()
    for i,res in observed.items():
        if kind=='picture':assert opt[i]['image_sha256']==keys[i]['meta']['image_sha256']
        answer=norm(keys[i]['target'])
        before,other=[norm(opt[i][k])==answer for k in [k1,k2]]
        votes=res.get('responses',[])
        swap=votes==['B','A']
        counts['n']+=1
        counts['original']+=int(before)
        counts['alternate']+=int(other)
        counts['both_orders_choose_alt']+=int(swap)
        counts['both_orders_choose_first']+=int(votes==['A','B'])
        counts['invalid_or_abstained']+=int(len(votes)!=2 or any(k not in ('A','B') for k in votes))
        counts['gain']+=int(swap and other and not before)
        counts['loss']+=int(swap and before and not other)
        counts['chosen']+=int(other if swap else before)
    results[kind]=dict(counts)
(D/'duel_stats.json').write_text(json.dumps(results,indent=2),'utf8')
print(results)
