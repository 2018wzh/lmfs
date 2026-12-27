"""On-host audit of the actual released entrants. Only actions, categories and counts leave the host."""
from pathlib import Path
import sys,os,re,math,json,gzip,hashlib
from collections import Counter
W=Path.cwd().parent
def safe(x):
    return x if isinstance(x,str) and re.fullmatch(r'[A-Za-z0-9_:.+-]{1,90}',x) else 'other'
def read(p):return json.loads(p.read_text())
def pack(tag):
    p=W/('protocol_'+tag)
    assert p.is_dir() and (p/'exit').read_text().strip()=='done 0'
    s=read(p/'trace_summary.json');m=s['match_summary'];assert m==read(p/'result.json')
    games=read(p/'report.json')
    assert [g['bank'] for g in games]==['01','03','06']
    assert m['weights']=='0e40a57cdb24ae5c5a63fca974e61fd41dbf526c91186f6a72d28309a3e08ef6'
    assert s['connections']==6 and m['cards']==48 and m['ports_closed'] and m['health']
    assert m['illegal']==m['timeouts']==m['other_protocol_errors']==0
    pairs=[];seen=set();ret={};ntext=nselect=ncalls=0; hashes=[]
    for addr in [W/m['logdir']/'decision-traces',p/'peer-traces']:
        logs=[]
        for f in addr.glob('trace-*.jsonl'):
            assert not f.stat().st_mode&0o077
            raw=f.read_bytes();j=list(map(json.loads,raw.splitlines()))
            assert j[0]['event']=='connected' and j[-1]['event']=='sealed' and j[-1]['complete'] and j[-2]['data']['reason']=='finished'
            assert j[0]['data']['weight']==m['weights'] and j[-1]['dropped']==j[-1]['unfinished_checks']==0
            assert [x['seq'] for x in j]==list(range(len(j)))
            starts={x['data']['request'] for x in j if x['event']=='model_begin'}
            ends={x['data']['request'] for x in j if x['event']=='model_end'}
            assert starts==ends and not starts.intersection(seen)
            seen.update(starts)
            logs.append((j[0]['data']['wall_time_ns'],hashlib.sha256(raw).hexdigest(),j))
        assert len(logs)==3
        pairs.append(sorted(logs))
    for g,left,right in zip(games,*pairs):
        bank=g['bank']
        assert abs(left[0]-right[0])<30_000_000_000
        hashes.extend([left[1],right[1]])
        events=read(p/(bank+'.json'))['events']
        for c in g['cards']:
            n=c['number'];kid=c['kind'];key=f'bank-{bank}-{n:02d}'
            assert key not in ret
            judge=[a for a in events if a.get('number')==n]
            accepted=[a for a in judge if a['action'] in ('answer','ask')]
            xs=[a['value'] for a in accepted if a['action']=='answer']
            info=dict(kind=kid,counts={safe(k):int(v)for k,v in c['counts'].items()},repeat_wrong=bool(kid!='object' and len(xs)==2 and xs[0]==xs[1]),agents={})
            ret[key]=info
            for tr in (left[2],right[2]):
                logs=[e for e in tr if e.get('number')==n and e.get('kind')==kid]
                assert logs
                teams={e['team'] for e in logs};assert len(teams)==1
                team=teams.pop();assert team in ('A','B') and team not in info['agents']
                calls=[z['data'] for z in logs if z['event']=='model_end']
                choices={z['rev']:z['data'] for z in logs if z['event']=='decision'}
                sen=[z for z in logs if z['event']=='sent' and z['data']['action'] in ('ask','answer')]
                control=[z for z in accepted if z['team']==team]
                assert len(sen)==len(control)
                acts=[];gen=[x for x in calls if x['op']=='generate' and x['status']=='ok']
                for item,official in zip(sen,control):
                    d=item['data'];a=choices[d['rev']];j=a['choice']
                    assert d['action']==official['action'] and d['value']==official['value']
                    act=dict(action=d['action'],source=safe(j['source']),valid=j['valid'],turn=item['turn'],conf=round(j['confidence'],3),eligible=len(a['candidates']) if isinstance(a['candidates'],list) else None)
                    if kid=='object':assert j['evidence']['remaining']==21-item['turn']
                    acts.append(act)
                hlp=Counter(z['data']['action'] for z in logs if z['event']=='sent')
                info['agents'][team]=dict(calls=len(calls),gen=len(gen),tokens=sum(x['tokens'] for x in gen),cut=sum(x['finish']=='length' for x in gen),
                    ops=dict(Counter(safe(t['op']) for t in calls)),
                    explicit=sum('<think>' in x['visible_text'] or '</think>' in x['visible_text'] for x in gen),
                    recorded=sum(z['event']=='candidate' for z in logs),checks=sum(z['event']=='check' for z in logs),
                    verification=dict(Counter(safe(z['data']['outcome'])for z in logs if z['event']=='verification')),
                    math_status=dict(Counter(safe(z['data']['status'])for z in logs if z['event']=='math_branch')),
                    fact_path=[(safe(z['data']['decision']),z['data']['calls'])for z in logs if z['event']=='math_facts'],
                    exclusions=sum(z['event']=='excluded' for z in logs),help=hlp['help'],pick=hlp['pick'],actions=acts)
                # Separate preview work from post-buzz work, preserving order but no answers.
                ctx=info['agents'][team]
                ctx['phase_requests']=dict(Counter(safe(e['phase']) for e in logs if e['event']=='model_end'))
                ctx['rank_events']=[]
                for ev in logs:
                    if ev['event']!='candidate':continue
                    en=ev['data']['entry'];proof=en['evidence']
                    if proof.get('replace_reason') is not None:
                        ctx['rank_events'].append(dict(phase=safe(ev['phase']),reason=safe(proof['replace_reason']),
                          retryable=proof.get('retryable'),source=safe(en['source'])))
                ctx['hint_phases']=sorted(set(safe(e['phase']) for e in logs if e['event']=='snapshot' and e['data'].get('hint')))
                ntext+=len(gen);ncalls+=len(calls);nselect+=len(acts)
    assert len(ret)==48 and len(seen)==ncalls==s['events']['model_end']==s['events']['model_begin']
    assert ntext==s['events']['visible_outputs'] and nselect==s['events']['submissions_with_decision']
    print(tag,len(ret),ncalls,ntext,nselect)
    return dict(trace_sha256=hashes,cards=ret)
if __name__=='__main__':
    assert __debug__ and W.name=='v6_review_1224'
    out={k:pack(k)for k in ('sprint_best','sprint_mb4')}
    blob=json.dumps(out,ensure_ascii=True,separators=(',',':')).encode()
    assert b'\\u' not in blob
    with gzip.open(sys.argv[1],'xb')as f:f.write(blob)
    print(len(blob),hashlib.sha256(blob).hexdigest())
