from train_gate import *
from collections import defaultdict
a={ (r['id'],r['shift']):r.get('answer','').strip() for r in read(D/'preference_judge.jsonl') }
ys=json.loads((D/'contrast_keys.json').read_text('utf8'))
assert len(a)==384 and len(ys)==192
stats=defaultdict(Counter)
for key,r in ys.items():
    i=a[key,0]; j=a[key,1]
    s=stats[r['kind']]
    s['n']+=1
    if i not in ('A','B') or j not in ('A','B'):
        s['invalid']+=1
        continue
    s['normal_correct']+=int(i==r['winner'])
    s['reverse_correct']+=int(j!=r['winner'])
    s['both_correct']+=int(i==r['winner'] and i!=j)
    s['same_letter']+=int(i==j)
print(dict(stats))
(D/'pref_report.json').write_text(json.dumps(stats,indent=2)+'\n','utf8')
