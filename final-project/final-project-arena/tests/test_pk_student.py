import asyncio
import json
import httpx
from examples.model_client import ModelClient


async def infer(client,state):
    return await ModelClient(client,"team-model").infer(state)


def test_multimodal(monkeypatch):
    monkeypatch.setenv("VLLM_MODEL","team-model")
    def reply(request):
        body=json.loads(request.content)
        assert request.url.path=="/v1/chat/completions"
        assert body["model"]=="team-model"
        text,image=body["messages"][0]["content"]
        assert "提示" in text["text"]
        assert image["image_url"]["url"]=="data:image/png;base64,AAAA"
        return httpx.Response(200,json={"choices":[{"message":{"content":"答复"}}]})

    async def check():
        async with httpx.AsyncClient(base_url="http://model/v1/",transport=httpx.MockTransport(reply)) as c:
            assert await infer(c,dict(prompt="测试",kind="picture",events=[],hint="提示",
                                      image="data:image/png;base64,AAAA"))=="答复"
    asyncio.run(check())


def test_poem_preserves_original_and_current_mask(monkeypatch):
    monkeypatch.setenv("VLLM_MODEL", "team-model")
    messages = []
    def reply(request):
        content = json.loads(request.content)["messages"][0]["content"]
        messages.append(content[0]["text"])
        return httpx.Response(200, json={"choices":[{"message":{"content":"答复"}}]})

    async def check():
        async with httpx.AsyncClient(base_url="http://model/v1/", transport=httpx.MockTransport(reply)) as c:
            for hint in (None, "＿云＿＿，山＿＿水。"):
                await infer(c, dict(prompt="＿＿＿＿，＿＿＿＿。", hint=hint, kind="poem", image="", events=[]))
    asyncio.run(check())
    assert all("＿＿＿＿，＿＿＿＿。" in m for m in messages)
    assert "＿云＿＿，山＿＿水。" in messages[1] and "云" not in messages[0]


def test_grid_text_only(monkeypatch):
    monkeypatch.setenv("VLLM_MODEL","team-model")
    prompt="--Test Input--\n[[0, 1], [2, 3]]"
    def reply(request):
        assert json.loads(request.content)["messages"]==[{"role":"user","content":prompt}]
        return httpx.Response(200,json={"choices":[{"message":{"content":"[[0]]"}}]})
    async def check():
        async with httpx.AsyncClient(base_url="http://model/v1/",transport=httpx.MockTransport(reply)) as c:
            assert await infer(c,dict(prompt=prompt,kind="arc",events=[],hint=None,image="unused"))=="[[0]]"
    asyncio.run(check())


def test_object_action():
    from examples.student_agent import object_action
    for prefix in ("ASK ","ASK: ","ask：","提问：",""):
        assert object_action(prefix+"它是活的吗？")==("ask","它是活的吗？")
    assert object_action("ANSWER: 苹果")==("answer","苹果")
    assert object_action("苹果")==("answer","苹果")


def test_object_context(monkeypatch):
    monkeypatch.setenv("VLLM_MODEL","team-model")
    def reply(request):
        messages=json.loads(request.content)["messages"]
        assert len(messages)==1
        text=messages[0]["content"][0]["text"]
        for item in ["食品","是水果吗","不是","是主食吗","裁判回应","第 3/20"]:
            assert item in text
        return httpx.Response(200,json={"choices":[{"message":{"content":"ANSWER: 米饭"}}]})
    async def check():
        history=[dict(team="A",turn=1,action="ask",value="是水果吗"),
                 dict(team="A",turn=1,action="no"),
                 dict(team="B",turn=2,action="ask",value="是主食吗"),
                 dict(team="B",turn=2,action="yes")]
        async with httpx.AsyncClient(base_url="http://model/v1/",transport=httpx.MockTransport(reply)) as c:
            await infer(c,dict(prompt="食品",kind="object",events=history,hint=None,image="",turn=3,team="A"))
    asyncio.run(check())


def test_duplicate_preview_and_new_revision():
    from examples.pk_agent import play
    from types import SimpleNamespace
    class Socket:
        sent=[]
        async def send(self,text):
            self.sent.append(json.loads(text))
        async def __aiter__(self):
            for rev in (2,2,1,5):
                yield json.dumps(dict(rev=rev,phase="preview",number=1,active=None,
                                      score={},prompt="same",hint=None))
    ws=Socket()
    args=SimpleNamespace(manual=True,model_url="http://model/v1/")
    async def check():
        await play(ws,args,asyncio.Queue())
    asyncio.run(check())
    assert [(m["rev"],m["action"]) for m in ws.sent]==[(2,"received"),(5,"received")]


def test_student_callbacks_and_revision_guard(monkeypatch):
    """只替换学生策略，所有收发均由原通信循环负责。"""
    from types import SimpleNamespace
    from examples import pk_agent

    async def scenario():
        calls=[]
        preview_ready=asyncio.Event()
        started=asyncio.Event()
        class Custom:
            def __init__(self,model,*,help_if_free):
                self.model=model
            async def reset(self):
                calls.append("reset")
                self.cache={}
            async def on_preview(self,state):
                assert sent[-1]["action"]=="received"
                self.cache["draft"]="候选"
                preview_ready.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    calls.append("cancelled")
            async def should_buzz(self,state):
                assert state["image"]=="preview-image"
                return self.cache["draft"]=="候选"
            async def choose_tile(self,state):
                return 5
            async def should_help(self,state):
                calls.append("help")
                return state["kind"]=="cast"
            async def answer(self,state):
                if state["kind"]=="cast":
                    assert state["hint"] and state["image"]=="updated"
                    return self.cache["draft"]
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    return "stale"
            async def ask_or_guess(self,state):
                assert self.cache=={}
                return ("ask","是动物吗？")
        sent=[]
        queue=asyncio.Queue()
        class Socket:
            async def send(self,text):
                sent.append(json.loads(text))
                queue.put_nowait(sent[-1])
            async def __aiter__(self):
                s=dict(kind="cast",number=1,team="A",active="A",online=["A","B"],
                    remaining=5,paused=False,events=[],tiles=[1],picked=[],hint=None)
                def frame(rev,phase,**values):
                    s.update(rev=rev,phase=phase,**values)
                    return json.dumps(s)
                yield frame(1,"preview",image="preview-image")
                assert (await queue.get())["action"]=="received"
                await preview_ready.wait()
                yield frame(2,"buzz",image="")
                assert (await queue.get())["action"]=="buzz"
                yield frame(3,"answer",image="preview-image")
                assert await queue.get()==dict(action="pick",value=5,rev=3)
                yield frame(4,"answer",picked=["A"],tiles=[1,5])
                assert (await queue.get())["action"]=="help"
                yield frame(5,"answer",image="updated",hint="额外格",
                            events=[dict(action="help",team="A")])
                assert await queue.get()==dict(rev=5,action="answer",value="候选")
                yield frame(6,"answer",number=2,kind="poem",events=[],inherited="A")
                await started.wait()
                yield frame(7,"answer",number=3,kind="object",inherited=None,hint=None)
                assert await queue.get()==dict(rev=7,action="ask",value="是动物吗？")
                yield frame(8,"finished")
        monkeypatch.setattr(pk_agent,"StudentAgent",Custom)
        args=SimpleNamespace(manual=False,model_url="http://model/v1/",model="test",
                             wait=False,help_if_free=False)
        await asyncio.wait_for(pk_agent.play(Socket(),args,asyncio.Queue()),4)
        assert calls==["reset","cancelled","help","reset","reset","help"]
        assert [m["rev"] for m in sent]==[1,2,3,4,5,7]
    asyncio.run(scenario())


def test_action_validation_and_help():
    from examples.pk_agent import decide,may_help
    from types import SimpleNamespace
    import pytest
    async def scenario():
        async def no(s):return False
        async def bad(s):return "bad"
        custom=SimpleNamespace(should_buzz=no,should_help=no,choose_tile=bad,answer=bad,ask_or_guess=bad)
        assert await decide(custom,dict(phase="buzz"),False) is None
        s=dict(phase="answer",team="A",active="A",kind="cast",picked=[],tiles=[1],
               inherited="A",events=[],hint="shared")
        assert may_help(s)
        with pytest.raises(ValueError,match="choose_tile"):
            await decide(custom,s,False)
        s["kind"]="math"
        assert not may_help(s)
        with pytest.raises(ValueError,match="选项"):
            await decide(custom,s,False)
        s["kind"]="object"
        with pytest.raises(ValueError,match="ask_or_guess"):
            await decide(custom,s,False)
    asyncio.run(scenario())
