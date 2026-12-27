"""Check audit completeness without exporting a single question or model response."""
from pathlib import Path
import json, collections,sys
from collections import Counter
def inspect_dirs(dirs,weight):
    table=Counter()
    kinds={}
    connections=set()
    requests=set()
    summary={}
    for d in dirs:
        files=sorted(d.glob('trace-*.jsonl'))
        assert len(files)==3,(d.name,len(files))
        for f in files:
            assert not f.stat().st_mode & 0o077
            rows=list(map(json.loads,f.read_text('utf8').splitlines()))
            assert rows[0]['event']=='connected'
            assert rows[0]['data']['weight']==weight and rows[0]['data']['policy']=='policy08'
            assert rows[-1]['event']=='sealed' and rows[-1]['complete'] and not rows[-1]['dropped']
            assert rows[-2]['event']=='closed' and rows[-2]['data']==dict(last_phase='finished',reason='finished')
            assert rows[-1]['unfinished_checks']==0
            connection=rows[-1]['connection']
            assert connection==rows[0]['data']['connection'] and connection not in connections
            connections.add(connection)
            assert list(range(len(rows)))==[x['seq'] for x in rows]
            events=Counter(x['event'] for x in rows)
            assert events['serialization_failure']==events['check_capture_failed']==0
            starts=set()
            sent=set()
            decisions=set()
            cards=set()
            for row in rows:
                data=row.get('data',{})
                event=row['event'];kind=row.get('kind')
                if kind:
                    bucket=kinds.setdefault(kind,Counter())
                    if event in ('candidate','model_end','check','verification','context','no_action','superseded'):bucket[event]+=1
                if event=='snapshot' and row.get('phase')=='preview':cards.add(row['number'])
                if event=='decision':decisions.add((row['rev'],row.get('generation')))
                if event in ('model_begin','model_end'):
                    key=data['request']
                    if event=='model_begin':
                        assert key not in requests
                        requests.add(key)
                        starts.add(key)
                    else:
                        starts.remove(key)
                        table['request_'+data['status']]+=1
                        if data['status']=='ok' and data['op']=='generate':
                            assert 'visible_text' in data
                            table['visible_outputs']+=1
                            table['explicit_tags']+=int('<think>' in data['visible_text'] or '</think>' in data['visible_text'])
                if event=='sent':
                    rev,act=data['rev'],data['action']
                    assert rev not in sent
                    sent.add(rev)
                    if act in ('answer','ask'):
                        assert (rev,row.get('generation')) in decisions
                        table['submissions_with_decision']+=1
                    if kind:bucket['sent_'+act]+=1
            assert not starts
            assert cards==set(range(1,17)),len(cards)
            table.update(events)
            table['question_views']+=len(cards)
    assert set(kinds)==set('math code poem object arc cast picture riddle'.split())
    return dict(connections=len(connections),events=table,by_kind=kinds)

def check(root):
    r=json.loads((root/'result.json').read_text())
    assert r['ports_closed'] and r['health'] and not r['illegal'] and not r['timeouts'] and not r['paid']
    assert r['weights']=='5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3'
    logs=root.parent/r['logdir']/'decision-traces'
    result=inspect_dirs([logs,root/'peer-traces'],r['weights'])
    assert result['events']['submissions_with_decision']==sum(r['actions']['attempts'].get(a,0) for a in ('answer','ask'))
    games=json.loads((root/'report.json').read_text())
    assert len(games)==3
    repeats=Counter();extra=Counter();objs=Counter()
    for game in games:
        ev=json.loads((root/(game['bank']+'.json')).read_text())['events']
        for q in game['cards']:
            sub=[e for e in ev if e['number']==q['number']]
            a=[e for e in sub if e['action']=='answer']
            if q['kind']=='object':
                objs['cards']+=1
                objs['guesses']+=len(a)
                objs['asked']+=q['counts'].get('ask',0)
                objs['guessed_cards']+=int(len(a)>0)
                objs['last_turn_guesses']+=sum(v['turn'] in (19,20) for v in a)
                objs['proxy_correct']+=q['counts'].get('correct',0)
            elif len(a)==2:
                k=q['kind'];extra[k]+=1
                repeats[k]+=int(a[0]['value']==a[1]['value'])
    result.update(same_answer=repeats,second_chance=extra,objects=objs,match_summary=r)
    print(json.dumps(result,indent=2))
if __name__=='__main__':check(Path(sys.argv[1]).resolve())
