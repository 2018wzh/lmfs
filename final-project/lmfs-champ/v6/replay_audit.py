"""Count stale receipts by action on the judge side, without modifying player inputs or timings."""
from pathlib import Path
from collections import Counter
import json, asyncio, sys
from replay_clock import W, V, run

class Tap:
    def __init__(self,ws,stats):
        self.ws,self.stats,self.last=ws,stats,'unknown'
    def __getattr__(self,name):return getattr(self.ws,name)
    async def __aiter__(self):
        async for raw in self.ws:
            msg=json.loads(raw)
            a=msg.get('action') if isinstance(msg,dict) else None
            self.last=a if a in ('received','buzz','pick','help','answer','ask') else 'unknown'
            self.stats['attempts'][self.last]+=1
            yield raw
    async def send(self,raw,*args,**kwargs):
        # The practice judge sends a compact error response inline before reading its next action.
        if isinstance(raw,str) and len(raw)<128 and raw.startswith('{"error"') and json.loads(raw).get('error')=='stale':
            self.stats['stale'][self.last]+=1
        return await self.ws.send(raw,*args,**kwargs)

async def main(out):
    assert out.parent==W
    sys.path.insert(0,str(V/'live'))
    import rehearse
    original=rehearse.pk.AgentConnection
    metrics=dict(attempts=Counter(),stale=Counter())
    class Observed(original):
        async def __aenter__(self):
            return Tap(await super().__aenter__(),metrics)
    rehearse.pk.AgentConnection=Observed
    try:await run(out)
    finally:
        rehearse.pk.AgentConnection=original
        with (out/'action_counts.json').open('x') as f:json.dump(metrics,f,indent=2)
    games=json.loads((out/'report.json').read_text())
    for key in ('buzz','help','pick','ask','answer'):
        legal=sum(g['counts'].get(key,0) for g in games)
        assert legal+metrics['stale'][key]==metrics['attempts'][key],key
    assert not metrics['stale']['answer'] and not metrics['stale']['ask']
if __name__=='__main__':asyncio.run(main(Path(sys.argv[1]).resolve()))
