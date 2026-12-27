"""LMFS PK player. Use --manual for protocol checks without a GPU."""
import argparse
import ipaddress
from copy import deepcopy
import asyncio
import json
import os
import threading
import sys
from http import HTTPStatus

import httpx
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed


from .model_client import ModelClient
from .student_agent import StudentAgent


def may_help(state):
    """只检查比赛规则，是否申请求助由 StudentAgent 决定。"""
    team = state["team"]
    if state.get("inherited") == team and state["kind"] != "cast":
        return False
    return not any(e["action"] == "help" and e.get("team") == team for e in state["events"])


async def decide(agent, state, wait):
    """每个版本最多返回一个 (action, value)。None 表示无需发送。"""
    phase = state["phase"]
    if phase == "preview":
        await agent.on_preview(state)
        return None
    if phase == "buzz":
        if wait:
            return None
        buzz = await agent.should_buzz(state)
        if type(buzz) is not bool:
            raise TypeError("should_buzz 应返回 bool")
        return ("buzz", None) if buzz else None
    if phase != "answer" or state["active"] != state["team"]:
        return None
    kind = state["kind"]
    if kind == "cast" and state["team"] not in state["picked"]:
        tile = await agent.choose_tile(state)
        if type(tile) is not int or not 1 <= tile <= 9 or tile in state["tiles"]:
            raise ValueError("choose_tile 应返回未揭开的 1–9 整数")
        return "pick", tile
    if may_help(state):
        help_now = await agent.should_help(state)
        if type(help_now) is not bool:
            raise TypeError("should_help 应返回 bool")
        if help_now:
            return "help", None
    if kind == "object":
        result = await agent.ask_or_guess(state)
        if not isinstance(result, tuple) or len(result)!=2 or result[0] not in ("ask","answer"):
            raise ValueError("ask_or_guess 应返回 ('ask', 问题) 或 ('answer', 名称)")
        action, text = result
    else:
        action, text = "answer", await agent.answer(state)
    if not isinstance(text,str) or not text.strip() or len(text)>32000:
        raise ValueError("作答正文应为 1–32000 字符的非空字符串")
    if kind == "math" and state["hint"]:
        text = text.strip().upper()
        if text not in ("A","B","C","D"):
            raise ValueError("数学求助后应提交一个选项字母")
    return action, text


async def play(ws,args,commands):
    """管理一条比赛连接。回执、计时与消息版本由平台负责。"""
    async with httpx.AsyncClient(
        base_url=args.model_url,
        headers={"Authorization":"Bearer "+os.getenv("VLLM_API_KEY","EMPTY")},
        trust_env=False,timeout=None) as client:

        agent = None if args.manual else StudentAgent(
            ModelClient(client, args.model), help_if_free=args.help_if_free)
        latest = {}
        task = None
        number = None
        loop = asyncio.get_running_loop()

        async def send(rev, action, value=None):
            if latest.get("rev") == rev:
                await ws.send(json.dumps(dict(action=action,value=value,rev=rev)))

        async def manual():
            while True:
                line = await commands.get()
                action, _, value = line.partition(" ")
                if latest and (action!="pick" or value.isdigit()):
                    await send(latest["rev"],action,int(value) if action=="pick" else value)

        async def handle(snapshot, received_at):
            nonlocal number
            try:
                deadline = received_at + snapshot["remaining"] - .15
                if loop.time() >= deadline:
                    return
                async with asyncio.timeout_at(deadline):
                    if number != snapshot["number"]:
                        await agent.reset()
                        number = snapshot["number"]
                    state = deepcopy(snapshot)
                    state["remaining"] = max(0, snapshot["remaining"]-(loop.time()-received_at))
                    result = await decide(agent, state, args.wait)
                if result and loop.time() < deadline:
                    await send(snapshot["rev"], *result)
            except TimeoutError:
                print("策略执行超时",snapshot["phase"],flush=True)
            except Exception as exc:
                print("智能体执行失败",snapshot["phase"],type(exc).__name__,str(exc)[:200],flush=True)

        console = asyncio.create_task(manual()) if args.manual else None
        try:
            async for msg in ws:
                received_at = loop.time()
                s = json.loads(msg)
                if "error" in s:
                    print(s,flush=True)
                    continue
                if latest and s["rev"] <= latest["rev"]:
                    continue
                if s["phase"]=="buzz" and latest.get("number")==s["number"]:
                    s["image"]=latest.get("image","")
                latest = s
                if s["phase"]=="preview":
                    await send(s["rev"],"received")
                if task:
                    task.cancel()
                    await asyncio.gather(task,return_exceptions=True)
                    task=None
                if args.manual:
                    print("题",s["number"],s["phase"],"作答",s["active"],
                          s["score"],s["prompt"],s["hint"],flush=True)
                if s["phase"] in ("finished","aborted"):
                    break
                if args.manual or s["paused"] or len(s["online"])!=2:
                    continue
                if s["phase"] in ("preview","buzz","answer") and s["remaining"] is not None:
                    task = asyncio.create_task(handle(s, received_at))
        finally:
            for t in (task,console):
                if t:
                    t.cancel()
            await asyncio.gather(*(t for t in (task,console) if t),return_exceptions=True)


async def announce(judge, web_port, port):
    url=f"http://{judge}:{web_port}/api/agent-presence"
    last=None
    async with httpx.AsyncClient(trust_env=False,timeout=3,follow_redirects=False) as client:
        while True:
            try:
                reply=await client.post(url,params={"port":port},headers={"X-LMFS-Agent":"1"})
                reply.raise_for_status()
                status="报到成功，网页填写 "+reply.json()["address"]
                delay=15
            except (httpx.HTTPError,ValueError,KeyError,TypeError):
                status="自动报到未成功，正在重试。请检查裁判地址、网页端口和网络。同网段可直接连接。"
                delay=5
            if status!=last:
                print(status,flush=True)
                last=status
            await asyncio.sleep(delay)


async def service(args,ready=None):
    os.environ["VLLM_MODEL"]=args.model
    commands=asyncio.Queue()
    if args.manual:
        loop=asyncio.get_running_loop()
        def read_commands():
            for line in sys.stdin:
                if loop.is_closed():return
                loop.call_soon_threadsafe(commands.put_nowait,line.rstrip())
        threading.Thread(target=read_commands,daemon=True).start()
    occupied=False
    def check(conn,request):
        if getattr(args,"judge_ip",None) and conn.remote_address[0]!=args.judge_ip:
            return conn.respond(HTTPStatus.FORBIDDEN,"judge IP only")
        if request.path=="/health":
            reply=conn.respond(HTTPStatus.CONFLICT if occupied else HTTPStatus.OK,
                               "busy" if occupied else "ready")
            reply.headers["X-LMFS-Agent"]="1"
            return reply
        if request.path!="/play":
            return conn.respond(HTTPStatus.NOT_FOUND,"unknown path")
        if occupied:
            return conn.respond(HTTPStatus.CONFLICT,"busy")
    async def handler(ws):
        nonlocal occupied
        if occupied or ws.subprotocol!="lmfs.v1":
            await ws.close(1008)
            return
        occupied=True
        try:
            while not commands.empty():commands.get_nowait()
            await play(ws,args,commands)
        except ConnectionClosed:
            pass
        finally:
            occupied=False
    async with serve(handler,getattr(args,"host","127.0.0.1"),args.port,process_request=check,origins=[None],
                     subprotocols=["lmfs.v1"],max_size=16000000,compression=None) as server:
        port=server.sockets[0].getsockname()[1]
        print("智能体服务已启动",port,args.model,flush=True)
        if ready:ready.set_result(port)
        job=None
        if getattr(args,"judge_ip",None) and getattr(args,"host","127.0.0.1")!="127.0.0.1":
            job=asyncio.create_task(announce(args.judge_ip,getattr(args,"judge_port",8080),port))
        try:
            await server.serve_forever()
        finally:
            if job:
                job.cancel()
                await asyncio.gather(job,return_exceptions=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--judge-ip",type=lambda value:str(ipaddress.IPv4Address(value)))
    parser.add_argument("--judge-port",type=int,default=8080,help="裁判网页端口，默认 8080")
    parser.add_argument("--port",type=int,required=True)
    parser.add_argument("--model-url",default=os.getenv("VLLM_BASE_URL","http://127.0.0.1:8001/v1/"))
    parser.add_argument("--model",default=os.getenv("VLLM_MODEL","team-model"))
    parser.add_argument("--manual",action="store_true")
    parser.add_argument("--wait",action="store_true",help="不主动抢答")
    parser.add_argument("--help-if-free",action="store_true")
    args=parser.parse_args()
    if args.host!="127.0.0.1" and not args.judge_ip:parser.error("远程监听需指定 --judge-ip")
    try:asyncio.run(service(args))
    except KeyboardInterrupt:pass


if __name__=="__main__":
    main()
