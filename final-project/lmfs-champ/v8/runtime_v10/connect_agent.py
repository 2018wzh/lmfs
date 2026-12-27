from harness.sandbox import SandboxPool

"""Direct arena client for the production runtime."""
import argparse
import asyncio
import inspect
import ipaddress
import json
import os
import secrets
import time
import httpx

try:
    from websockets.asyncio.client import connect
except ImportError:
    from websockets import connect
from websockets.exceptions import WebSocketException
from harness import pk_server as pk

PROTOCOL = "lmfs.v1"
OPTIONS = dict(
    compression=None,
    subprotocols=[PROTOCOL],
    open_timeout=7,
    close_timeout=2,
    ping_interval=5,
    ping_timeout=10,
    max_size=16000000,
)
if "proxy" in inspect.signature(connect).parameters:
    OPTIONS["proxy"] = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge-ip", required=True, type=ipaddress.IPv4Address)
    parser.add_argument("--judge-port", type=int, default=8080)
    parser.add_argument("--tls", action="store_true")
    parser.add_argument("--model-url", default=os.getenv("VLLM_BASE_URL", "http://127.0.0.1:28635/v1/"))
    parser.add_argument("--model", default=os.getenv("VLLM_MODEL", os.path.abspath("../base_mb")))
    args = parser.parse_args(argv)
    if not 1 <= args.judge_port <= 65535:
        parser.error("--judge-port must be in 1..65535")
    return args


async def run(args, backend, sandbox, *, sleep=asyncio.sleep):
    scheme = "wss" if args.tls else "ws"
    url = f"{scheme}://{args.judge_ip}:{args.judge_port}/api/agent-connect"
    key = secrets.token_urlsafe(32)
    delay = 1
    while True:
        started = None
        try:
            async with connect(url, **OPTIONS) as ws:
                started = time.monotonic()
                if ws.subprotocol != PROTOCOL:
                    raise RuntimeError("裁判未启用主动接入")
                await ws.send(json.dumps({"resume": key}))
                hello = json.loads(await asyncio.wait_for(ws.recv(), 7))
                if not isinstance(hello, dict):
                    raise ValueError("invalid hello")
                print("竞技场连接码", hello["code"], "（仅交给本局裁判）", flush=True)
                handler = pk.MatchSessionHandler(
                    backend, sandbox=pk.audit.Checks(sandbox) if os.getenv("LMFS_TRACE_DIR") else sandbox
                )
                await handler.play(ws)
                code = getattr(
                    ws, "close_code", getattr(getattr(ws, "protocol", None), "close_code", None)
                )
                if code in (None, 1000):
                    print("本局连接结束，正在领取新连接码", flush=True)
                    key = secrets.token_urlsafe(32)
                    delay = 1
                    continue
        except (OSError, asyncio.TimeoutError, WebSocketException, ValueError, KeyError):
            pass
        if started is not None and time.monotonic() - started > 10:
            delay = 1
        print(f"连接中断，{delay} 秒后重试", flush=True)
        await sleep(delay)
        delay = min(delay * 2, 10)


async def service(args):
    base = httpx.URL(args.model_url)
    if base.scheme not in ("http", "https") or not base.host:
        raise ValueError("invalid --model-url")
    backend = pk.create_backend(args.model, pk._normalize_port_from_url(args.model_url))
    try:
        backend.client.base_url = base.copy_with(path=base.path.rstrip("/").removesuffix("/v1") + "/")
        with SandboxPool(max_workers=2) as sandbox:
            await run(args, backend, sandbox)
    finally:
        await backend.client.aclose()


if __name__ == "__main__":
    try:
        asyncio.run(service(parse_args()))
    except KeyboardInterrupt:
        pass
