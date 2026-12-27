"""Pre-specified top-two confirmation, with the truth joined only on Windows."""
from pathlib import Path
from collections import Counter
import json
base=Path(__file__).resolve().parent/'contrast_aot'
meta={r['id']:r for r in json.loads((base/'metadata.json').read_text('utf8'))}
rows=list(map(json.loads,(base/'duels.jsonl').read_text('utf8').splitlines()))
assert len(meta)==110 and 0<len(rows)<=220 and len(rows)==len(set((r['id'],r['tiles']) for r in rows))
stats=Counter()
for r in rows:
    q=meta[r['id']]
    assert q['split']=='train'
    target=q['candidates'].index(q['name'])
    a,b=r['top']
    votes=r['votes']
    assert len(votes)==2 and a!=b and all(v['winner'] in (a,b,-1) for v in votes)
    swap=all(v['winner']==b and v['margin'] is not None and v['margin']>=.80 for v in votes)
    stats['n']+=1
    stats['initial']+=int(a==target)
    stats['top_two']+=int(target in [a,b])
    stats['invalid']+=int(any(v['winner']==-1 for v in votes))
    stats['both_same']+=int(votes[0]['winner']==votes[1]['winner']!=-1)
    stats['changed']+=int(swap)
    stats['gain']+=int(swap and b==target)
    stats['loss']+=int(swap and a==target)
    stats['after']+=int((b if swap else a)==target)
assert stats['after']-stats['initial']==stats['gain']-stats['loss']
report=dict(scope='training images, single work, two different first-tile views each, not independent',
            model='qwen4-35b-a3b',orders=2,required_margin=.8,observations=dict(stats),
            continue_to_student=stats['gain']>stats['loss']+2)
print(report)
(base/'duel_report.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
