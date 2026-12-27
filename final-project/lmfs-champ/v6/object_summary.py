"""Paired 20Q diagnostics. Keep every seat/opponent combination together for each target."""
from pathlib import Path
from collections import Counter,defaultdict
import json,random,statistics,re,sys

ROOT=Path(__file__).resolve().parent
def summarize(d):
    x=json.loads((d/'summary.json').read_text('utf8'))
    rows=[json.loads(row) for row in (d/'games.jsonl').read_text('utf8').splitlines()]
    assert len(rows)==x['total_games']==x['valid_games']==192
    assert x['scoring_errors']==x['leakage_errors']==0 and x['max_qengine_concurrency']<=4
    assert all(r['valid'] and not r['scoring_error'] and not r['leakage_errors'] and r['strategy']=='Adaptive-EF' for r in rows)
    scores={(r['target_name'],r['opponent'],r['seat']):r['net_score'] for r in rows}
    assert len(scores)==192 and all(n==4 for n in Counter(k[0] for k in scores).values())
    summary={k:x[k] for k in ['total_games','valid_games','elapsed_s','scoring_errors','leakage_errors','max_qengine_concurrency']}
    summary.update(Counter(r['outcome'] for r in rows))
    summary.update(mean_net=round(statistics.mean(scores.values()),4),degraded=sum(r['degraded_turns'] for r in rows))
    return scores,summary
def paired(scores,ref):
    assert scores.keys()==ref.keys()
    groups=defaultdict(list)
    for k in scores:groups[k[0]].append(scores[k]-ref[k])
    assert len(groups)==48 and all(len(v)==4 for v in groups.values())
    deltas=[statistics.mean(groups[k]) for k in sorted(groups)]
    rng=random.Random(38945)
    estimates=sorted(sum(rng.choices(deltas,k=48))/48 for _ in range(10000))
    return dict(groups=48,delta=round(statistics.mean(deltas),4),percentile_95=[round(estimates[i],4) for i in [249,9749]])
def run(tag):
    assert re.fullmatch('[a-z0-9_]+',tag)
    base=ROOT.parent/'v5/evidence'
    folders={'B4E2':base/'obj_b4e2_full','A3':base/'obj_a3_full'}
    if tag!='controls':folders[tag]=ROOT/'evidence'/tag
    data={k:summarize(d) for k,d in folders.items()}
    result=dict(scope='offline 20Q proxy, 48 targets, paired on seat and opponent; historical controls, no official grade',
                totals={name:a[1] for name,a in data.items()},b4_minus_a3=paired(data['B4E2'][0],data['A3'][0]))
    if tag!='controls':
        result['candidate_minus_b4']=paired(data[tag][0],data['B4E2'][0])
        result['candidate_minus_a3']=paired(data[tag][0],data['A3'][0])
        with (folders[tag]/'paired.json').open('x') as f:json.dump(result,f,indent=2)
    print(result)
if __name__=='__main__':run(sys.argv[1])
