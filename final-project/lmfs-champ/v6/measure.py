"""Offline candidate audit after the model has exited; no calls to the model."""
from pathlib import Path
import sys,json
from collections import Counter
from eval import eval_dev as ev
d=Path(sys.argv[1])/'dev28'
meta=json.loads((d/'dev_v41_run.json').read_text())
s=json.loads((d/'dev_v41_summary.json').read_text())
assert meta['split']=='dev' and s['snapshot']=='local_bank_sha256'
assert not s['calib_requests'] and not s['locked_holdout_requests']
rows=list(map(json.loads,(d/'dev_v41_details.jsonl').open()))
gold=dict(ev.read_dev('dev',ev.ROOT/'contracts/split_manifest.json',ev.ROOT/'benchmark/banks'))
assert len(rows)==len(gold)==448 and {r['id'] for r in rows}==set(gold)
poetry=Counter()
exceptions=Counter()
for r in rows:
    if r['diagnostics'].get('solver_error'):exceptions[r['diagnostics']['solver_error']['type']]+=1
    if r['kind']!='poem':continue
    card=gold[r['id']]
    pre=ev.pp.extract_poem_skeleton(card['prompt']).has_prefix_blanks
    key='pre' if pre else 'post'
    poetry[key+'_fast']+=int(r['fast_grade']=='correct')
    poetry[key+'_final']+=int(r['final_grade']=='correct')
    check=r['diagnostics'].get('v6_verify',{}).get('meta',{})
    poetry['ranked']+=int(bool(check.get('scores')))
    poetry['rank_failure']+=int(any('fallback' in a for a in check.get('attempts',[])))
    opts=check.get('candidates',[])+[r['fast'],r['final']]
    poetry[key+'_available']+=int(any(ev.grade(card,t,None)[0]=='correct' for t in opts if t))
print(json.dumps(dict(score=s['final_points'],correct={k:t['final_correct'] for k,t in s['by_kind'].items() if k!='object'},
 errors=s['error_tag_counts'],poem=poetry,exceptions=exceptions,p95=s['final_p95_ms'],http400=s['http_400_count'],empty=s['output_flags']['final_empty']),indent=2))
