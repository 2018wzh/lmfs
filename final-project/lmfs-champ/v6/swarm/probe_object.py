"""Reproduce the live / proxy clock mismatch using only the compiled decision paths and an artificial history."""
import asyncio, json, sys
from types import SimpleNamespace
from harness.pk_server import MatchSessionHandler
from harness.object_policy import ObjectPolicy
from harness.solvers import ObjectSolver

class Fake:
    def __init__(self):self.sent=[]
    async def generate(self, req):
        return SimpleNamespace(text="合成猜测" if "不进行提问" in req.prompt else "合成提问？")
    async def send(self, message):
        self.sent.append(json.loads(message)['action'])

async def decision(turn,seconds):
    f=Fake()
    game=MatchSessionHandler(f,solvers={'object':ObjectSolver(object_policy='adaptive_ef')})
    actor='A' if turn%2 else 'B'
    events=[]
    for i in range(1,turn):
        stamp=dict(team='A' if i%2 else 'B',turn=i,rev=i*2,number=15)
        events.extend([dict(stamp,action='ask',value='q'+str(i)),dict(stamp,action='no')])
    game.latest=dict(team=actor,active=actor,kind='object',number=15,turn=turn,rev=2*turn,
                     phase='answer',prompt='synthetic',remaining=seconds,events=events)
    try:
        await game._decide_and_send(f,game.latest)
        assert len(f.sent)==1
        candidate=game.session.best_candidate()
        return (f.sent[0],candidate.meta['diagnostics']['remaining'])
    finally:
        await game._close_current_session()

async def main():
    live=[await decision(i,9.9) for i in (1,18,19,20)]
    urgent=await decision(1,1.9)
    async def gen(q,*args,**kwargs):return '合成'
    policy=ObjectPolicy(mode='adaptive_ef')
    proxy=[(await policy.decide(dict(turn=i,remaining=21-i,active='A',events=[]),gen)).action for i in (1,18,19,20)]
    assert proxy==['ask','ask','answer','answer']
    if '--fixed' in sys.argv:
        assert [x[0] for x in live]==proxy and [x[1] for x in live]==[20,3,2,1]
        assert urgent==('ask',20)
    else:
        assert [x[0] for x in live]==['ask']*4 and [x[1] for x in live]==[9]*4
        assert urgent==('answer',1)
    print(json.dumps(dict(turns=[1,18,19,20],live=live,short_first=urgent,proxy=proxy)))
if __name__=='__main__':asyncio.run(main())
