"""Synthetic, CPU only. Import the composed contender from a temporary working directory."""
import asyncio,io,json,os,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import redirect_stderr
from reproduce import D
from build_trace import populate
from collections import Counter

async def main(root):
    sys.path.insert(0,str(root))
    from harness import trace_log as trace, pk_server
    from serving.backend import VLLMBackend,GenerationRequest
    from harness.session import QuestionSession
    import httpx
    assert root in Path(trace.__file__).parents and root in Path(pk_server.__file__).parents
    from probe_riddle import Replay
    from probe_object import decision
    assert await decision(19,9.9)==('answer',2)
    assert await decision(20,9.9)==('answer',1)
    assert await decision(1,1.9)==('ask',20)
    async def handle(req):
        response={"choices":[{"text":"visible-synthetic","finish_reason":"stop","token_ids":[815]}]}
        data="data: "+json.dumps(response)+"\n\ndata: [DONE]\n\n"
        return httpx.Response(200,text=data,headers={"Content-Type":"text/event-stream"})
    async with VLLMBackend("synthetic",transport=httpx.MockTransport(handle)) as backend:
        traces=root/'trace'
        async def match():
            h=pk_server.MatchSessionHandler(backend)
            s=Replay(h,[])
            await h.play(s)
            assert h.session is None
            assert [m['action'] for m in s.sent]==['received','buzz','answer']
            assert all(set(m)=={'rev','action','value'} for m in s.sent)
            return s.sent
        with patch.dict(os.environ,LMFS_TRACE_DIR=''):
            control=await match()
        with patch.dict(os.environ,LMFS_TRACE_DIR=str(traces)):
            choices=await asyncio.gather(match(),match())
            assert choices==[control,control]
        files=list(traces.glob('*.jsonl'))
        assert len(files)==2
        for f in files:
            rows=list(map(json.loads,f.read_text('utf8').splitlines()))
            assert [x['seq'] for x in rows]==list(range(len(rows)))
            events=Counter(r['event'] for r in rows)
            assert rows[0]['event']=='connected' and rows[-1]['complete'] and rows[-1]['dropped']==0
            assert rows[-2]['data']['reason']=='disconnected' and rows[-2]['data']['last_phase']!='finished'
            assert events['model_begin']==events['model_end']==2
            assert events['decision']==events['purged']==1
            assert events['candidate']==2
            assert all(r['data']['visible_text']=='visible-synthetic' for r in rows if r['event']=='model_end')
            assert not any(key in f.read_text('utf8') for key in ('"prompt":','"reference":','"image":','"pending":'))
            assert [r['data']['action'] for r in rows if r['event']=='sent']==['received','buzz','answer']
        # A blocked log path must warn and must not block a protocol submission.
        bad=root/'bad-path'
        bad.write_text('occupied')
        err=io.StringIO()
        with patch.dict(os.environ,LMFS_TRACE_DIR=str(bad)),redirect_stderr(err):
            assert await match()==control
        assert 'TRACE_WRITE_FAILED' in err.getvalue() and 'TRACE_INCOMPLETE' in err.getvalue()
        # A cancelled request belongs to its dispatch revision and cannot write a candidate.
        sink=trace.Recorder(traces)
        token=trace._log.set(sink)
        try:
            @trace.observe
            async def generate(self,req):
                await asyncio.sleep(15)
            trace.bind(dict(rev=7,number=1,kind='arc'),'old')
            task=asyncio.create_task(generate(None,GenerationRequest("not-logged")))
            await asyncio.sleep(.01)
            trace.bind(dict(rev=9,number=2,kind='poem'),'new')
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
            trace.emit('new_event')
        finally:
            trace._log.reset(token)
            assert await sink.close()
        a,b,c,end=map(json.loads,sink.path.read_text('utf8').splitlines())
        assert a['rev']==b['rev']==7 and b['data']['status']=='cancelled' and c['rev']==9
        assert 'not-logged' not in sink.path.read_text('utf8')
        import threading
        for timeout in (.02,1):
            sink=trace.Recorder(traces)
            token=trace._log.set(sink)
            start,finish=threading.Event(),threading.Event()
            def work(code):
                start.set()
                finish.wait(timeout=1.5)
                return {'status':'done','result':1}
            wrapped=trace.Checks(SimpleNamespace(eval_math_calc=work))
            task=asyncio.create_task(asyncio.to_thread(wrapped.eval_math_calc,'x'))
            assert await asyncio.to_thread(start.wait,1)
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
            trace._log.reset(token)
            if timeout==1:asyncio.get_running_loop().call_later(.04,finish.set)
            with redirect_stderr(io.StringIO()):
                complete=await sink.close(phase='finished',reason='finished',timeout=timeout)
            finish.set()
            summary=list(map(json.loads,sink.path.read_text('utf8').splitlines()))
            assert summary[-1]['complete']==complete==(timeout==1)
            assert summary[-1]['unfinished_checks']==int(timeout!=1)
            if complete:assert summary[0]['event']=='check'
    print(json.dumps(dict(concurrent_matches=len(files),wire_identical=True,isolated=True,cancellation_bound=True,
                          failure_visible=True,original_state_cleared=True,object_turns_correct=True)))

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        populate(root)
        asyncio.run(main(root))
