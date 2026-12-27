"""Measure dispatch, acknowledgement, buzz and accepted actions using the judge's clock.
Preserve the official practice engine. Write only millisecond timing counters outside it.
"""
from pathlib import Path
import asyncio, sys, hashlib, json, math
from collections import defaultdict
W=Path('/sata/public/zhw/lmfs-v6')
V=W.parent/'lmfs-v5'

def sample(g):
    by_rev={s['rev']:s for s in g.audit['states']}
    assert len(by_rev)==len(g.events)
    nobs=defaultdict(list)
    def add(key,v):
        assert math.isfinite(v) and v>=-.2, (key,v)
        nobs[key].append(round(max(v,0),3))
    for d in g.audit['deliveries']:
        if 'received_ms' not in d:continue
        state=by_rev[d['rev']]
        assert state['phase']=='preview'
        add('preview_to_ack',d['received_ms']-state['ms'])
        if 'send_ms' in d:add('send_to_ack',d['received_ms']-d['send_ms'])
    prev=None
    for e in g.events:
        s=by_rev[e['rev']]
        if e['action']=='buzz_open':
            add('ack_skew',e['ack_skew_ms'])
        if e['action']=='buzz':
            assert prev['phase']=='buzz'
            add('buzz_open_to_winner',s['ms']-prev['ms'])
        if e['action'] in ('answer','ask'):
            assert prev['phase']=='answer' and prev['active']==e['team']
            assert prev['deadline_ms'] is not None
            add('accepted_margin',prev['deadline_ms']-s['ms'])
            add('last_view_to_action',s['ms']-prev['ms'])
            add(g.setup.cards[e['number']-1].kind+'_accepted_margin',prev['deadline_ms']-s['ms'])
        prev=s
    return nobs

async def run(out):
    assert out.resolve().parent==W and not (out/'clock.json').exists()
    assert hashlib.sha256((V/'live/rehearse.py').read_bytes()).hexdigest()=='a8fe81350d8c53f86035b22948942188110554f213028c97973af4a73ebe684f'
    assert hashlib.sha256((V/'practice/pk.py').read_bytes()).hexdigest()=='ac8c7a9684d3a3434209496bc0c38918426be2344c8331817d59ab1689a8eae9'
    sys.path.insert(0,str(V/'live'))
    import rehearse
    active=[]
    class Metered(rehearse.ObservedGame):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            active.append(self)
    rehearse.ObservedGame=Metered
    await rehearse.main(out)
    assert len(active)==3
    values=defaultdict(list)
    for g in active:
        assert g.phase=='finished' and g.bank in ('01','03','06')
        for key,data in sample(g).items():values[key].extend(data)
    def summary(a):
        a=sorted(a)
        return dict(n=len(a),minimum=a[0],median=a[math.ceil(len(a)*.5)-1],
                    p95=a[math.ceil(len(a)*.95)-1],maximum=a[-1])
    result={k:summary(v) for k,v in sorted(values.items())}
    assert result['preview_to_ack']['n']==96 and result['ack_skew']['n']==48
    result.update(units='ms',clock='judge monotonic',scope='3 Dev games. Two agents share a loopback backend. No external network.')
    with (out/'clock.json').open('x') as f:json.dump(result,f,indent=2)
    print(result,flush=True)
if __name__=='__main__':asyncio.run(run(Path(sys.argv[1])))
