"""Read only the two player-side journals after the match. Output category counts, never model responses."""
from pathlib import Path
import json,sys
from collections import Counter,defaultdict
def profile(folder):
    d=folder.resolve()
    report=json.loads((d/'result.json').read_text())
    paths=[d.parent/report['logdir']/'decision-traces',d/'peer-traces']
    counts=defaultdict(Counter)
    all_events=Counter()
    sources=defaultdict(Counter)
    nfiles=0
    for entry in paths:
        for f in entry.glob('trace-*.jsonl'):
            rows=[json.loads(line) for line in f.read_text().splitlines()]
            assert rows[-1]['complete'] and rows[-1]['event']=='sealed' and rows[-2]['data']['reason']=='finished'
            nfiles+=1
            actions={}
            prior={}
            attempts=Counter()
            for r in rows:
                e=r['event']
                data=r.get('data',{})
                k=r.get('kind')
                all_events[e]+=1
                if not k:continue
                z=counts[k]
                if e=='model_begin':
                    z['calls']+=1
                    if k=='code' and data['op']=='generate':
                        attempts[r['number']]+=1
                if e=='model_end':
                    z[data['status']]+=1
                    if data['op']=='generate' and data['status']=='ok':
                        z['output_tokens']+=data['tokens']
                        z['completed_text']+=1
                if e=='candidate':
                    z['candidate_recorded']+=1
                    candidate=data['entry']
                    if candidate['source'].endswith('_fast'):
                        prior[r['generation']]=candidate['answer']
                if e=='decision':
                    z['decisions']+=1
                    actions[r['rev']]=data['choice']
                if e=='sent':
                    a=data['action']
                    z['sent_'+a]+=1
                    if a in ('answer','ask'):
                        c=actions[data['rev']]
                        sources[k][c['source']]+=1
                        if k=='object':
                            z['in_final_two']+=int(r['turn'] in (19,20))
                            z['guesses_in_final_two']+=int(r['turn'] in (19,20) and a=='answer')
                            z['turn_counts_consistent']+=int(c['evidence'].get('remaining')==21-r['turn'])
                        if k=='code':
                            z['submitted_after_over_ten_calls']+=int(attempts[r['number']]>10)
                            z['submitted_after_exactly_nineteen_calls']+=int(attempts[r['number']]==19)
                        if k in ('riddle','picture','code','math','poem') and r.get('generation') in prior:
                            z['has_same_generation_fast']+=1
                            z['changed_from_fast']+=int(c['answer']!=prior[r['generation']])
                        if not c['valid']:z['invalid_selected']+=1
                if e=='check':
                    z['checks']+=1
                if e=='verification':z['verify_'+data['outcome']]+=1
                if e=='no_action':z['empty_or_expired']+=1
    assert nfiles==6 and len(counts)==8
    return dict(files=nfiles,events=all_events,kinds=counts,submitted_sources=sources)
if __name__=='__main__':
    print(json.dumps(profile(Path(sys.argv[1])),indent=2))
