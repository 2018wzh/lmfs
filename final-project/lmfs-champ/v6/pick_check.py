"""Grade teacher picks by the already measured two-tile outcome, never by the unrevealed image."""
from role_gate import *
from collections import defaultdict
def evaluate():
    reference={r['id']:r for r in json.loads((ROOT/'metadata.json').read_text('utf8'))}
    table={(r['id'],r['tiles'],r['shift']):canonical(r) for source in ('rollouts','second_view') for r in read(ROOT/(source+'.jsonl')) if not r.get('error')}
    totals=defaultdict(Counter)
    for r in read(ROOT/'pick_trial.jsonl'):
        idx=r['id'];gold=reference[idx]['candidates'].index(reference[idx]['name'])
        first=r['tiles']
        default='5' if first!='5' else '2'
        chosen=r.get('proposal','').strip()
        valid=chosen in list('123456789') and chosen!=first
        if not valid:chosen=default
        s=totals[r['view']]
        s['n']+=1;s['invalid']+=int(not valid)
        center=[table.get((idx,first+default,i))==gold for i in (0,1)]
        proposal=[table.get((idx,first+chosen,i))==gold for i in (0,1)]
        s['different']+=int(chosen!=default)
        s['center']+=center[0];s['pick']+=proposal[0]
        s['rescued']+=int(proposal[0] and not center[0]);s['lost']+=int(center[0] and not proposal[0])
        s['stable_center']+=int(all(center));s['stable_pick']+=int(all(proposal))
    assert all(x['n']==220 for x in totals.values()) and len(totals)==2
    print(dict(totals))
    (ROOT/'pick_report.json').write_text(json.dumps(totals,indent=2)+'\n','utf8')
if __name__=='__main__':evaluate()
