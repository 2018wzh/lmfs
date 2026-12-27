"""Only run via remote_review.py. Join accepted actions in three frozen practice games."""
W=Path.cwd().parent
p=W/'protocol_v7finalnoon'
s=(p/'trace_summary.json').read_bytes()
assert sha256(s).hexdigest()=='904123ad7f870641f1bc37df938d7f67a27d9f5959dcb7dd6292e0b0b82a5e13'
summary=json.loads(s)
m=summary['match_summary']
assert m['cards']==48 and summary['connections']==6 and m['ports_closed'] and not m['timeouts'] and not m['illegal']
games=json.loads((p/'report.json').read_bytes())
assert [g['bank'] for g in games]==['01','03','06']
files=[]
traces=[]
for addr in (W/m['logdir']/'decision-traces',p/'peer-traces'):
    triplet=[]
    for f in addr.glob('trace-*.jsonl'):
        data=f.read_bytes()
        files.append(sha256(data).hexdigest())
        log=list(map(json.loads,data.splitlines()))
        assert log[-1]['event']=='sealed' and log[-1]['dropped']==0 and log[-1]['complete']
        assert log[0]['data']['weight']==m['weights']
        triplet.append((log[0]['data']['wall_time_ns'],log))
    assert len(triplet)==3
    traces.append(sorted(triplet))
joined={}
for g,left,right in zip(games,*traces):
    bank=g['bank']
    events=json.loads((p/(bank+'.json')).read_bytes())['events']
    for c in g['cards']:
        n=c['number'];k=c['kind'];i=ident(f'bank-{bank}-{n:02d}')
        assert i not in joined and i in a and a[i]['kind']==k
        actions=[e for e in events if e.get('number')==n and e['action']in ('ask','answer')]
        turns=[]
        native=Counter()
        for tr in (left[1],right[1]):
            logs=[e for e in tr if e.get('number')==n and e.get('kind')==k]
            assert len({v['team']for v in logs})==1
            team=logs[0]['team']
            selected={v['rev']:v['data']for v in logs if v['event']=='decision'}
            sent=[v for v in logs if v['event']=='sent' and v['data']['action'] in ('ask','answer')]
            native.update(v['data']['state']for v in logs if v['event']=='native_segment')
            check=[v for v in actions if v['team']==team]
            assert len(check)==len(sent)
            for item,u in zip(sent,check):
                d=item['data']
                assert d['value']==u['value'] and d['action']==u['action']
                assert item['rev'] in selected
                turns.append((item['turn'],d['action']))
        assert len(turns)==len(actions)
        submitted=[x['value']for x in actions if x['action']=='answer']
        asks=[x['value']for x in actions if x['action']=='ask']
        joined[i]=dict(k=k,ask=len(asks),guesses=len(submitted),correct=int(c['counts'].get('correct',0)),
            distinct_asks=len(set(asks)),distinct_answers=len(set(submitted)),guess_turns=sorted(t for t,name in turns if name=='answer'),
            same_as_a=any(x==a[i]['final'] for x in submitted),same_as_b=any(x==b[i]['final'] for x in submitted),
            native=sum(native.values()),closed=native['closed'])
assert len(joined)==48 and sum(v['ask']+v['guesses']for v in joined.values())==summary['events']['submissions_with_decision']
obj={}
for i,u,v in pairs('object'):
    def summarize(r):
        raw=r['requests'][0]['text'].strip()
        choices=r['diagnostics']['top_candidates']
        return dict(n_lines=len(raw.splitlines()),question=raw.endswith(('?','？')),unparsed=not bool(choices),repeats=len(set(choices))<len(choices))
    obj[i]=dict(a=summarize(u),b=summarize(v),identical=u['diagnostics']['top_candidates']==v['diagnostics']['top_candidates'])
print(json.dumps(dict(practice=joined,objects=obj,sha=sorted(files)),separators=(',',':')))
