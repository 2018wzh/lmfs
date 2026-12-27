from base import *
from fractions import Fraction
from riddle import norm
from factory18 import poems
out=''
files=sorted(D.glob('*.jsonl'))
assert len(files)==3
for f in files:
 l=list(rows(f));k=l[0]['kind'];counts=Counter(x['meta']['source'] for x in l)
 a=audit(f)
 assert a['bank52_leakage_hits']==0 and all(x['bank52_leakage_hits']==0 and x['kind']==k and x['prefix']==x['prompt'].splitlines()[0] for x in l)
 if k=='math':
    grids=set()
    for x in l:
        q=x['prompt'];t=x['target']
        assert q.startswith('[CALC]\n') and re.fullmatch(r'# VARS: [^\n]+\n# EQ: [^\n]+\n(?:.*\n)*result = [^\n]+',t)
        assert Fraction(str(sb.eval_math_calc(t)['result']))==Fraction(x['final'])
        g=tuple(re.findall(r'^\d{3,}$',q,re.M))
        if g:
            key=(x['meta']['family'],g)
            assert key not in grids
            grids.add(key)
    assert len(l)>=2000 and counts['new']>=400
 if k=='poem':
    assert {(x['prompt'],x['target']) for x in poems()}<={(x['prompt'],x['target']) for x in l}
    works={int(x['family'][-3:]) for x in refs('poem')}
    books=json.loads(Path('../v5/raw/shijing.json').read_bytes())
    def clean(s):return pp.strip_non_cjk(unicodedata.normalize('NFKC',s))
    for x in l:
        q=x['prompt'];t=x['target'];i=x['meta']['work'];assert i in works
        assert len(t)==pp.extract_poem_skeleton(q).missing_count
        verse=clean(pp.reconstruct_poem(q,t).splitlines()[-1])
        assert any(verse in clean(s) for s in books[i-1]['content'])
    print(Counter(x['meta']['family'] for x in l))
 if k=='riddle':
    assert len(l)==len({norm(x['prompt']) for x in l})>=3500 and counts['new']>=1500
    assert all(x['prompt'].startswith('[RIDDLE]\n') and 0<len(x['target'])<=16 and '\n' not in x['target'] for x in l)
 print(k,len(l),counts,'bank52_leakage_hits',a['bank52_leakage_hits'],flush=True)
 out+=a['sha256']+'  '+f.name+'\n'
assert len(list(D.iterdir())) in [3,4]
(D/'SHA256SUMS').write_bytes(out.encode())
print(out,sha(out.encode()))
