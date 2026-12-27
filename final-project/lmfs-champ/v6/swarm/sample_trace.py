"""Export one marked, artificial connection from the real session handler and a stub HTTP transport."""
from pathlib import Path
import asyncio,sys,tempfile,os,json
from unittest.mock import patch
from build_trace import populate,D

async def run(root):
    import httpx
    sys.path.insert(0,str(root))
    from harness.pk_server import MatchSessionHandler
    from serving.backend import VLLMBackend
    from probe_riddle import Replay
    class Complete(Replay):
        async def __aiter__(self):
            async for s in super().__aiter__():yield s
            yield json.dumps(dict(rev=4,number=1,phase='result',kind='riddle',team='A',turn=1,
                    events=[dict(team='A',turn=1,action='answer'),dict(team='A',turn=1,action='correct')]))
            yield json.dumps(dict(rev=5,phase='finished',team='A',number=1,kind='riddle'))
    async def reply(req):
        payload=dict(choices=[dict(text='synthetic-answer',finish_reason='stop',token_ids=[17])])
        return httpx.Response(200,text='data: '+json.dumps(payload)+'\n\ndata: [DONE]\n\n')
    folder=root/'dummy'
    with patch.dict(os.environ,LMFS_TRACE_DIR=str(folder),LMFS_TRACE_WEIGHT='synthetic',LMFS_TRACE_POLICY='mock'):
        async with VLLMBackend('fixture',transport=httpx.MockTransport(reply)) as b:
            h=MatchSessionHandler(b)
            w=Complete(h,[])
            await h.play(w)
            assert len(w.sent)==3 and h.session is None
    log,=folder.glob('*.jsonl')
    a=list(map(json.loads,log.read_text('utf8').splitlines()))
    assert a[-1]['complete'] and a[-2]['data']['reason']=='finished'
    assert a[0]['data']['weight']=='synthetic'
    (D/'synthetic_example.jsonl').write_bytes(log.read_bytes())
    print('synthetic records',len(a))
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as p:
        root=Path(p)
        populate(root)
        asyncio.run(run(root))
