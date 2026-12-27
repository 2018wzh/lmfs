import asyncio
import json
import sys
from pathlib import Path
from dataclasses import fields

import httpx
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from serving.backend import VLLMBackend,GenerationRequest
from serving.launch_vllm import command
from eval.eval_dev import PublicQuestion, require_dev, arc_examples, grid_regex


def run(coro):
    return asyncio.run(coro)


class Tokenizer:
    def encode(self,text,add_special_tokens=False):
        return [ord(c) for c in text]


def selected(logs=range(9)):
    return {f"token_id:{i}":float(x) for i,x in zip(range(32,41),logs)}


def test_text_and_image_score():
    requests=[]
    def dispatch(request):
        body=json.loads(request.content)
        requests.append((request.url.path,body))
        assert body["logprob_token_ids"]==list(range(32,41))
        assert body["return_tokens_as_token_ids"]
        if request.url.path.endswith("/chat/completions"):
            item={"top_logprobs":[{"token":k,"logprob":v} for k,v in selected().items()]}
            return httpx.Response(200,json={"choices":[{"logprobs":{"content":[item]}}]})
        return httpx.Response(200,json={"choices":[{"logprobs":{"top_logprobs":[selected()]}}]})
    async def check():
        async with VLLMBackend("model",transport=httpx.MockTransport(dispatch)) as b:
            client=b.client
            a=await b.score("题目答案：",range(32,41))
            c=await b.score("题目答案：",range(32,41),b"fake-image")
            assert b.client is client
            assert a.logprobs==c.logprobs==tuple(float(i) for i in range(9))
            assert a.top1==40 and a.top2==39 and sum(a.probs)==pytest.approx(1)
            assert a.margin>0 and a.entropy>0
    run(check())
    assert len(requests)==2 and requests[0][1]["logprobs"]==0
    assert requests[1][1]["top_logprobs"]==0


def test_missing_selected_id_fails():
    def dispatch(request):
        values=selected()
        del values["token_id:40"]
        return httpx.Response(200,json={"choices":[{"logprobs":{"top_logprobs":[values]}}]})
    async def check():
        async with VLLMBackend("model",transport=httpx.MockTransport(dispatch)) as b:
            with pytest.raises(ValueError,match="omitted"):
                await b.score("答案：",range(32,41))
            with pytest.raises(ValueError,match="trigger"):
                await b.score("答案： ",range(32,41))
    run(check())


def test_stream_constraint_and_no_retry():
    calls=[]
    def dispatch(request):
        body=json.loads(request.content);calls.append(body)
        assert body["ignore_eos"] is False
        assert body["structured_outputs"]=={"regex":"[0-9]"}
        event={"choices":[{"text":"1","token_ids":[16],"finish_reason":"stop"}]}
        return httpx.Response(200,content=("data: "+json.dumps(event)+"\n\ndata: [DONE]\n\n").encode())
    async def check():
        async with VLLMBackend("model",transport=httpx.MockTransport(dispatch)) as b:
            result=await b.generate(GenerationRequest("grid",regex="[0-9]",ignore_eos=True))
            assert result.text=="1" and result.token_ids==(16,)
    run(check())
    assert len(calls)==1
    errors=[]
    def timeout(request):
        errors.append(request)
        raise httpx.ReadTimeout("timeout")
    async def failure():
        async with VLLMBackend("model",transport=httpx.MockTransport(timeout)) as b:
            with pytest.raises(httpx.ReadTimeout):await b.generate(GenerationRequest("test"))
    run(failure())
    assert len(errors)==1


def test_continuation_exact_boundary():
    def dispatch(request):
        ids=json.loads(request.content)["prompt"]
        return httpx.Response(200,json={"choices":[{"prompt_token_ids":ids,
             "prompt_logprobs":[None]+[{str(i):{"logprob":-.5}} for i in ids[1:]]}]})
    async def check():
        async with VLLMBackend("model",tokenizer=Tokenizer(),transport=httpx.MockTransport(dispatch)) as b:
            result=await b.score_continuation(["前"],["甲乙"])
            assert result.sequences[0].token_ids==(ord("甲"),ord("乙"))
            assert result.sequences[0].total_logprob == -1 and result.sequences[0].length==2
    run(check())


def test_cancel_closes_stream():
    class Slow(httpx.AsyncByteStream):
        closed=False
        async def __aiter__(self):
            yield b'data: {"choices":[{"text":"1","token_ids":[16]}]}\n\n'
            await asyncio.sleep(10)
        async def aclose(self):self.closed=True
    stream=Slow()
    async def check():
        async with VLLMBackend("model",transport=httpx.MockTransport(lambda r:httpx.Response(200,stream=stream))) as b:
            req=GenerationRequest("long",max_tokens=256)
            task=asyncio.create_task(b.generate(req))
            await asyncio.sleep(.01)
            await b.cancel(req.request_id)
            assert stream.closed and task.done() and req.request_id in b.cancelled_requests
    run(check())


def test_dev_only_and_public_interface():
    for split in ("calib","locked_holdout","official_dev"):
        with pytest.raises(ValueError):require_dev(split)
    require_dev("dev")
    assert {f.name for f in fields(PublicQuestion)}=={"id","kind","prompt","image"}
    assert "--no-enable-prefix-caching" in command(18084)
    assert '{"image":1,"video":0}' in command(18084)


def test_public_arc_parser():
    prompt="--Example 0--\nINPUT:\n[[1]]\nOUTPUT:\n[[2]]\n--Test Input--\n[[3,4]]"
    pairs,test=arc_examples(prompt)
    assert pairs==[([[1]],[[2]])]
    assert test==[[3,4]]
    assert grid_regex(pairs,test)=="[0-9]{2}(?:\\n[0-9]{2}){0}"


def test_v41_grid_mask_budget_and_flags():
    import base64,io,hashlib
    from PIL import Image
    from eval.eval_dev import cast_mask, grid_budget, output_flags
    im=Image.new("RGB",(10,11),"red"); b=io.BytesIO();im.save(b,"PNG")
    src="data:image/png;base64,"+base64.b64encode(b.getvalue()).decode()
    masked,tiles,digest=cast_mask("bank-01-01",src)
    raw=base64.b64decode(masked.split(",")[1]); assert hashlib.sha256(raw).hexdigest()==digest
    result=Image.open(io.BytesIO(raw));assert len(set(tiles))==2
    assert tiles[1]==(2 if tiles[0]==5 else 5)
    for k in range(1,10):
        r,c=divmod(k-1,3); assert result.getpixel((c*10//3,r*11//3))==((255,0,0) if k in tiles else (20,34,54))
    assert grid_budget([([[1]],[[2]])],[[3,4]])==19
    assert output_flags("<think>abc","")==dict(raw_empty=False,think_overflow=True,clean_empty=True)
    assert output_flags("","")==dict(raw_empty=True,think_overflow=False,clean_empty=True)

def test_warmup_protocol_prompts(monkeypatch):
    from serving.backend import GenerationResult
    from contracts.prompt_protocol import PREFIXES, ANSWER_TRIGGER
    prompts=[]
    async def generate(request):
        if request.regex:
            return GenerationResult(request.request_id,'111\n222',(1,),None,None,0)
        prompts.append(request.prompt)
        return GenerationResult(request.request_id,'x',(1,),None,None,0)
    async def noop(*args,**kwargs):
        return None
    async def check():
        async with VLLMBackend('model',transport=httpx.MockTransport(lambda _:httpx.Response(200))) as b:
            monkeypatch.setattr(b,'generate',generate)
            monkeypatch.setattr(b,'score',noop)
            monkeypatch.setattr(b,'score_continuation',noop)
            await b.warmup()
            assert b.ready
    run(check())
    assert [p.splitlines()[0] for p in prompts]==[PREFIXES[k] for k in ('code','arc_grid','poem','riddle')]
    assert all(p.endswith(ANSWER_TRIGGER) for p in prompts)


def test_generation_request_sampling_fields_forwarded():
    captured=[]
    def dispatch(request):
        body=json.loads(request.content)
        captured.append(body)
        event={"choices":[{"text":"ok","token_ids":[1],"finish_reason":"stop"}]}
        return httpx.Response(200,content=("data: "+json.dumps(event)+"\n\ndata: [DONE]\n\n").encode())
    async def check():
        async with VLLMBackend("model",transport=httpx.MockTransport(dispatch)) as b:
            await b.generate(GenerationRequest("default"))
            await b.generate(GenerationRequest("sampled",temperature=0.7,top_p=0.9,seed=42,stop=("END","\n")))
    run(check())
    assert captured[0]["temperature"]==0.0
    assert captured[0]["top_p"]==1.0
    assert "seed" not in captured[0]
    assert "stop" not in captured[0]
    assert captured[1]["temperature"]==0.7
    assert captured[1]["top_p"]==0.9
    assert captured[1]["seed"]==42
    assert captured[1]["stop"]==["END","\n"]


def test_generate_many_concurrency_timeout_and_cancel():
    import time
    from serving.backend import GenerationResult
    async def check_concurrency_and_timeout():
        active=0
        peak=0
        async with VLLMBackend("model",transport=httpx.MockTransport(lambda _:httpx.Response(200))) as b:
            async def fake_generate(req):
                nonlocal active, peak
                active+=1
                peak=max(peak,active)
                try:
                    if req.prompt=="slow":
                        await asyncio.sleep(2.0)
                    else:
                        await asyncio.sleep(0.03)
                    return GenerationResult(req.request_id,req.prompt,(1,),"stop",1.0,30.0)
                finally:
                    active-=1
            b.generate=fake_generate
            assert await b.generate_many([])==[]
            reqs=[
                GenerationRequest("fast1"),
                GenerationRequest("slow"),
                GenerationRequest("fast2"),
                GenerationRequest("fast3"),
                GenerationRequest("fast4"),
            ]
            res=await b.generate_many(reqs,deadline=time.monotonic()+0.25,max_inflight=2)
            assert peak<=2
            assert res[0] is not None and res[0].text=="fast1"
            assert res[1] is None
            assert res[2] is not None and res[2].text=="fast2"
            assert res[3] is not None and res[3].text=="fast3"
            assert res[4] is not None and res[4].text=="fast4"
    run(check_concurrency_and_timeout())

    async def check_cancel():
        cancelled=[]
        async with VLLMBackend("model",transport=httpx.MockTransport(lambda _:httpx.Response(200))) as b:
            started=asyncio.Event()
            async def fake_generate(req):
                started.set()
                await asyncio.sleep(5.0)
                return GenerationResult(req.request_id,"late",(1,),"stop",1.0,5000.0)
            async def fake_cancel(rid):
                cancelled.append(rid)
            b.generate=fake_generate
            b.cancel=fake_cancel
            reqs=[GenerationRequest("a"),GenerationRequest("b")]
            task=asyncio.create_task(b.generate_many(reqs,max_inflight=2))
            await asyncio.wait_for(started.wait(),timeout=1.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert set(r.request_id for r in reqs).issubset(set(cancelled))
    run(check_cancel())
