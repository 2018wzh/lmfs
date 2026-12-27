"""Manual multimodal matches. All game mutations run on the single ASGI loop."""
import asyncio
import ipaddress
import socket
from collections import deque
import psutil
from . import checks
from . import runtime
import base64
import io
import hashlib
import json
import os
import httpx
import ssl

# Build the shared client context before any per-team health deadline.
LOCAL_TLS = ssl.create_default_context()
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException
import secrets
import time
from pathlib import Path

from fastapi import Depends, HTTPException, Request
from contextlib import contextmanager
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
PLAN = ["arc"]*2 + ["picture"]*2 + ["poem"]*2 + ["riddle"]*2 + ["math"]*2 + ["code"]*2 + ["cast"]*2 + ["object"]*2
POINTS = {"code": 15, "cast": 15, "object": 25}
TEAMS = ("A", "B")
NO_BUZZ_PENALTY = 5


def other(t):
    return "B" if t == "A" else "A"


class Card(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    prompt: str = Field(min_length=1, max_length=16000)
    image: str = Field(default="", max_length=6000000)
    hint: str = Field(default="", max_length=4000)
    reference: str = Field(default="", max_length=16000)


class Timing(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preview_seconds: int = Field(default=5, ge=1, le=300)
    answer_seconds: int = Field(default=10, ge=1, le=600)
    code_seconds: int = Field(default=30, ge=1, le=600)
    help_seconds: int = Field(default=10, ge=0, le=300)
    receipt_skew_ms: int = Field(default=250, ge=1, le=5000)
    ask_cost: int = Field(default=0, ge=0, le=0)
    buzz_seconds: int = Field(default=20, ge=1, le=300)


class Setup(Timing):
    cards: list[Card] = Field(min_length=16, max_length=16)


def encode(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def prepare(cards, plan=PLAN, *, verify_only=False):
    if [q.kind for q in cards] != plan:
        raise ValueError("题目类型或顺序不符")
    for i, q in enumerate(cards, 1):
        if not q.prompt.strip() or (q.kind in ("arc", "cast", "picture") and not q.image):
            raise ValueError(f"第 {i} 题缺少题干或图片")
        if q.kind in ("picture", "poem", "math") and not q.hint.strip():
            raise ValueError(f"第 {i} 题缺少提示")
        if q.image:
            try:
                data = base64.b64decode(q.image.split(",")[-1], validate=True)
                with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as im:
                    if im.width * im.height > 16000000 or min(im.size) < 3:
                        raise ValueError()
                    if verify_only:
                        im.verify()
                        continue
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((1200, 1200))
                    q.image = encode(im)
            except Exception:
                raise ValueError(f"第 {i} 题图片无效") from None


class Game:
    def __init__(self, setup):
        self.setup = setup
        self.ready = bool(getattr(setup,"cards",None))
        self.bank = "custom"
        self.seed = None
        self.ports = {}
        self.released = {}
        self.online = {}
        self.rev = self.number = self.turn = 0
        self.phase = "lobby"
        self.active = self.pending = self.deadline = None
        self.score = dict.fromkeys(TEAMS, 0)
        self.used = dict.fromkeys(TEAMS, 0)
        self.events, self.tiles, self.hints, self.picked = [], [], {}, set()
        self.image = ""
        self.changed = asyncio.Event()
        self.frozen = None
        self.receipts = {}
        self.inherited = None
        self.origin = time.monotonic()
        self.created = time.time()
        self.jobs=set()
        self.check_rev = None
        self.checks = {}
        self.audit = dict(version=1, start_at=time.time(), states=[], deliveries=[], images={})
        self.sent_end = asyncio.Event()
        self.image_ids = {}
        self.help_timing = None

    def ms(self, stamp=None):
        return round(((time.monotonic() if stamp is None else stamp)-self.origin)*1000, 4)

    def acknowledge(self, team):
        if team in self.receipts:
            return
        stamp = time.monotonic()
        self.receipts[team] = stamp
        for row in reversed(self.audit["deliveries"]):
            if row["team"] == team and row["rev"] == self.rev:
                row["received_ms"] = self.ms(stamp)
                break

    def delivery(self, view):
        # Freeze mutable fields before either socket is written. Store each visible image once.
        public = dict(view)
        team = public.pop("team")
        image = public.pop("image")
        image_id = None
        if image:
            if image not in self.image_ids:
                key = hashlib.sha256(image.encode()).hexdigest()
                self.image_ids[image] = key
                self.audit["images"][key] = image
            image_id = self.image_ids[image]
        row = dict(rev=self.rev, team=team, status="queued", image_id=image_id,
                   context=json.loads(json.dumps(public,ensure_ascii=False)))
        self.audit["deliveries"].append(row)
        return row

    @property
    def card(self):
        return self.setup.cards[self.number-1] if self.number else None

    def phase_to(self, phase, seconds=None):
        self.phase = phase
        self.phase_seconds = seconds
        self.deadline = time.monotonic()+seconds if seconds is not None else None

    def record(self, action, **data):
        if action in ("start", "next") and self.phase=="preview" and self.tiles:
            data["tiles"] = self.tiles.copy()
        previous = self.events[-1]["score"] if self.events else dict.fromkeys(TEAMS,0)
        self.rev += 1
        self.audit["states"].append(dict(
            rev=self.rev, ms=self.ms(), phase=self.phase, turn=self.turn, active=self.active,
            initial_seconds=getattr(self,"phase_seconds",None), remaining=self.remaining(),
            deadline_ms=self.ms(self.deadline) if self.deadline is not None and self.frozen is None else None,
            paused=self.frozen is not None, help_timing=self.help_timing,
            delta={t:self.score[t]-previous[t] for t in TEAMS}))
        self.help_timing = None
        self.events.append(dict(rev=self.rev, at=time.time(), number=self.number,
                                action=action, score=self.score.copy(), **data))
        self.changed.set()
        self.changed = asyncio.Event()

    def remaining(self):
        if self.frozen is not None:
            return self.frozen
        return None if self.deadline is None else max(0, self.deadline-time.monotonic())

    def tile(self, n):
        if type(n) is not int or n not in range(1, 10) or n in self.tiles:
            raise ValueError("请选未揭开的 1–9 号格")
        self.tiles.append(n)
        raw = base64.b64decode(self.card.image.split(",")[1])
        im = Image.open(io.BytesIO(raw))
        w, h = im.size
        out = Image.new("RGB", im.size, "#142236")
        for k in self.tiles:
            r, c = divmod(k-1, 3)
            box = (c*w//3, r*h//3, (c+1)*w//3, (r+1)*h//3)
            out.paste(im.crop(box), box)
        self.image = encode(out)

    def open_card(self):
        self.inherited = None
        self.requested = set()
        self.number += 1
        self.turn = 0
        self.active = self.pending = None
        self.tiles, self.hints, self.picked = [], {}, set()
        self.image = "" if self.card.kind == "cast" else self.card.image
        # Independent of the starter and of the hidden character. Never expose future choices.
        self.help_order = list(range(1, 10))
        secrets.SystemRandom().shuffle(self.help_order)
        if self.card.kind == "cast":
            self.tile(self.help_order[0])
        self.receipts.clear()
        self.phase_to("preview",self.setup.preview_seconds)

    def assign(self, t):
        self.check_rev = None
        self.active = t
        self.pending = None
        self.turn += 1
        self.phase_to("answer", self.setup.code_seconds if self.card.kind == "code" else self.setup.answer_seconds)

    def tick(self):
        if self.deadline is None or self.frozen is not None or self.remaining() > 0:
            return
        if self.phase == "preview":
            skew = round(abs(self.receipts["A"]-self.receipts["B"])*1000,2) if len(self.receipts)==2 else None
            if skew is None or skew > self.setup.receipt_skew_ms:
                self.phase_to("sync_error")
                self.record("sync_error", ack_skew_ms=skew, received=list(self.receipts))
            else:
                self.phase_to("buzz", self.setup.buzz_seconds)
                self.record("buzz_open", ack_skew_ms=skew)
        elif self.phase == "buzz":
            for team in TEAMS:
                self.score[team] -= NO_BUZZ_PENALTY
            self.phase_to("result")
            self.record("no_buzz")
        else:
            self.pending = {"type": "timeout", "text": ""}
            self.phase_to("judge")
            self.record("timeout", team=self.active, turn=self.turn)

    def play(self, t, action, value=None):
        self.tick()
        if self.frozen is not None or len(self.online) != 2:
            raise ValueError("等待两队连接")
        if action == "buzz" and self.phase == "buzz":
            self.assign(t)
        elif self.phase == "answer" and self.active == t:
            kind = self.card.kind
            if action == "help" and t not in self.requested and (t != self.inherited or kind == "cast"):
                stamp = time.monotonic()
                hint = self.card.hint if kind in ("picture","poem","math") else "本题无提示"
                if kind == "cast":
                    n = next(x for x in self.help_order if x not in self.tiles)
                    self.tile(n)
                    hint = f"随机揭开 {n} 号格"
                self.requested.add(t)
                self.hints[t] = hint
                self.used[t] += 1
                if self.used[t] > 2:
                    self.score[t] -= 5
                before = self.deadline - stamp
                self.deadline += self.setup.help_seconds
                self.help_timing = dict(at_ms=self.ms(stamp), before=before,
                                        added=self.setup.help_seconds, after=self.deadline-stamp)
            elif action == "pick" and kind == "cast" and t not in self.picked:
                self.tile(value)
                self.picked.add(t)
            elif action == "answer" or (action == "ask" and kind == "object"):
                if kind == "cast" and t not in self.picked:
                    raise ValueError("请先选择一个格子")
                if not isinstance(value, str) or not value.strip() or len(value)>32000:
                    raise ValueError("回答须为 1–32000 字符")
                if kind == "math" and action == "answer" and t in self.hints:
                    value = value.strip().upper()
                    if value not in ("A", "B", "C", "D"):
                        raise ValueError("数学题求助后须提交一个选项字母（A、B、C 或 D）")
                try:
                    value.encode("utf8")
                except UnicodeEncodeError:
                    raise ValueError("非法字符") from None
                self.pending = dict(type=action, text=value)
                self.phase_to("judge")
            else:
                raise ValueError("本回合不允许此操作")
        else:
            raise ValueError("当前没有操作权")
        self.record(action, team=t, turn=self.turn, value=hint if action=="help" else value if action in ("pick","answer","ask") else None,
                    tiles=self.tiles.copy())

    def judge(self, action):
        self.tick()
        if action == "abort" and self.phase not in ("finished","aborted"):
            self.frozen = None
            self.phase_to("aborted")
        elif self.frozen is not None or len(self.online)!=2 and self.phase != "result":
            raise ValueError("请等待双方连接")
        elif action == "retry" and self.phase == "sync_error":
            self.receipts.clear()
            self.phase_to("preview",self.setup.preview_seconds)
        elif (action, self.phase) in (("start","lobby"),("next","result")):
            if not self.ready:
                raise ValueError("请先生成题目")
            if self.number == len(PLAN):
                self.phase_to("finished")
            else:
                self.open_card()
        elif self.phase == "judge":
            t = self.active
            allowed = {"ask": ("yes","no"), "timeout": ("wrong",),
                       "answer": ("correct","wrong")}[self.pending["type"]]
            is_object = self.card.kind == "object"
            if is_object and self.pending["type"] != "timeout":
                allowed = ("yes","no","inappropriate","correct","wrong")
            if action not in allowed:
                raise ValueError("判定与提交类型不符")
            details = dict(turn=self.turn)
            if is_object:
                details = dict(turn=self.turn, submitted_as=self.pending["type"],
                               value=self.pending["text"])
            if action == "correct":
                self.score[t] += POINTS.get(self.card.kind,10)
                self.phase_to("result")
            else:
                if not is_object:
                    self.score[t] -= 5
                if self.card.kind == "object" and self.turn >= 20:
                    for team in TEAMS:
                        self.score[team] -= 5
                    details["unresolved"] = True
                    self.phase_to("result")
                elif self.card.kind == "object" or self.turn == 1:
                    recipient = other(t)
                    self.assign(recipient)
                    if (action == "wrong" and t in self.hints
                            and self.card.kind in ("picture", "poem", "math", "cast")):
                        self.hints[recipient] = self.hints[t]
                        self.inherited = recipient
                else:
                    self.phase_to("result")
            self.record(action, team=t, **details, inherited=self.inherited if action=="wrong" and self.phase=="answer" else None)
            return
        else:
            raise ValueError("请先完成当前判定")
        self.record(action)

    def view(self, role):
        q = self.card
        admin = role == "admin"
        visible = self.events if admin else []
        if not admin and q and q.kind!="object":
            visible = []
            submitted = None
            for event in self.events:
                if event["number"] != self.number:
                    continue
                action = event["action"]
                if action == "answer":
                    submitted = event
                elif action in ("correct","wrong","timeout","no_buzz","help","pick"):
                    if action in ("correct","wrong") and submitted:
                        visible.append(submitted)
                        submitted = None
                    visible.append(event)
        if not admin and q and q.kind=="object":
            # Publish only adjudicated turns. The judge, not a model prefix, determines the action.
            for event in self.events:
                if event["number"] == self.number and event["action"] in ("help","no_buzz"):
                    visible.append(event)
                if event["number"]!=self.number or "submitted_as" not in event:
                    continue
                verdict=event["action"]
                data={k:event[k] for k in ("team","turn","number","rev","at","score")}
                if event["submitted_as"]=="timeout":
                    visible.append(dict(data,action="timeout"))
                else:
                    kind="ask" if verdict in ("yes","no","inappropriate") else "answer"
                    visible.append(dict(data,action=kind,value=event["value"]))
                visible.append(dict(data,action=verdict))
        return dict(**({"checks": self.checks.get(self.check_rev) if self.phase=="judge" else None, "ports": self.ports,"ready":self.ready,"bank":self.bank,"timing":self.setup.model_dump(include=set(Timing.model_fields))} if admin else {"team": role}), ask_cost=self.setup.ask_cost, buzz_seconds=self.setup.buzz_seconds, rev=self.rev, phase=self.phase, remaining=self.remaining(),
            paused=self.frozen is not None, online=list(self.online), score=self.score,
            used=self.used, active=self.active, turn=self.turn,
            number=self.number, kind=q.kind if q else "", prompt=q.prompt if q else "",
            points=POINTS.get(q.kind,10) if q else 0, image="" if q and q.kind=="arc" and not admin else self.image,
            tiles=self.tiles.copy(), picked=sorted(self.picked), events=visible,
            inherited=self.inherited,
            hint=self.hints if admin else next((e["value"] for e in reversed(visible) if e["action"]=="help"),None),
            pending=self.pending if admin else None, reference=q.reference if q and admin else None)


def endpoint(value):
    if isinstance(value,int) or value.isdecimal():
        return f"127.0.0.1:{value}"
    return value.removeprefix("http://").rstrip("/")


PRIVATE_NETS = tuple(map(ipaddress.IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))


def remote_agents():
    return runtime.public() or os.getenv("ARENA_REMOTE_AGENTS")=="1"


def automatic_agents():
    return remote_agents() and not any(os.getenv(k,"").strip() for k in (
        "ARENA_AGENT_HOSTS","ARENA_AGENT_NETWORKS"))


def agent_ports():
    configured=os.getenv("ARENA_AGENT_PORTS")
    return {int(p) for p in configured.split(",")} if configured else range(9000,10000)


def address_scope(request):
    """Trust the ASGI socket address only. Host and forwarded headers are client input."""
    public = remote_agents()
    hosts = os.getenv("ARENA_AGENT_HOSTS", "").strip()
    cidrs = os.getenv("ARENA_AGENT_NETWORKS", "").strip()
    interfaces = {}
    if public:
        for group in psutil.net_if_addrs().values():
            for addr in group:
                if addr.family == socket.AF_INET:
                    interfaces[addr.address] = addr.netmask
    networks = []
    if hosts or cidrs:
        try:
            for raw, exact in ((hosts, True), (cidrs, False)):
                if raw:
                    for item in raw.split(","):
                        net = ipaddress.IPv4Network(item.strip())
                        if net.prefixlen < 32 and exact:
                            raise ValueError
                        if not any(net.subnet_of(n) for n in PRIVATE_NETS) and not (
                                not public and net.prefixlen == 32 and net.network_address.is_loopback):
                            raise ValueError
                        networks.append(net)
        except ValueError:
            raise HTTPException(503,"智能体地址配置无效，请检查内网地址或网段") from None
    elif not public:
        networks.append(ipaddress.IPv4Network("127.0.0.1/32"))
    else:
        local = (request.scope.get("server") or ("",))[0]
        mask = interfaces.get(local)
        if mask:
            interface = ipaddress.IPv4Interface(f"{local}/{mask}")
            if any(interface.ip in n for n in PRIVATE_NETS):
                networks.append(ipaddress.IPv4Network((local, max(24, interface.network.prefixlen)), strict=False))
    return networks, interfaces


def scope_hint(request):
    networks, _ = address_scope(request)
    if automatic_agents():
        scope = ("、".join(map(str,networks))+"，其他内网地址" if networks else "内网地址")
        return f"填写开发机 IPv4:端口。{scope}需由智能体自动报到。端口 {os.getenv('ARENA_AGENT_PORTS') or '9000–9999'}。"
    if os.getenv("ARENA_AGENT_HOSTS","").strip():
        scope = "助教指定的内网地址"
    else:
        scope = "、".join(map(str,networks))
    ports = os.getenv("ARENA_AGENT_PORTS") or "9000–9999"
    return f"填写开发机 IPv4:端口。允许范围 {scope}，端口 {ports}。"


class Ports(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    A: int | str
    B: int | str

    def checked(self, request):
        pool=agent_ports()
        networks, local = address_scope(request)
        result={}
        for team,value in self.model_dump().items():
            try:
                host,port=endpoint(value).split(":")
                ip=ipaddress.IPv4Address(host)
                if not port.isascii() or not port.isdecimal() or not 1024<=int(port)<=65535 or int(port) not in pool:
                    raise ValueError()
                direct=any(ip in net and (net.prefixlen >= 31 or
                           ip not in (net.network_address,net.broadcast_address)) for net in networks)
                registered=(automatic_agents() and
                            request.app.state.presence.get((host,int(port)),0)>time.monotonic())
                if host in local or not (direct or registered):
                    raise ValueError()
                result[team]=f"{ip}:{int(port)}"
            except ValueError:
                raise HTTPException(422,f"{team} 队地址不可用。"+scope_hint(request)) from None
        if result["A"]==result["B"]:
            raise HTTPException(422,"两队地址不能相同")
        return result


class ConnectSetup(Timing):
    ports: Ports


def generate(seed,bank,settings):
    setup=Setup(cards=runtime.draw(seed,bank),**settings)
    prepare(setup.cards)
    return setup


class MatchSetup(Setup):
    ports: Ports


class AgentConnection(connect):
    def process_redirect(self, exc):
        return exc


async def probe(port):
    try:
        async with httpx.AsyncClient(trust_env=False,verify=LOCAL_TLS) as client, asyncio.timeout(3):
            async with client.stream("GET", f"http://{endpoint(port)}/health") as r:
                return r.status_code == 200 and r.headers.get("x-lmfs-agent") == "1"
    except (TimeoutError, httpx.HTTPError):
        return False


END = ("finished", "aborted")


async def dispatch(g):
    while True:
        g.tick()
        event = g.changed
        phase = g.phase
        rev = g.rev
        batch = []
        remaining = g.remaining()
        # Serialize both views before starting either network write.
        teams = list(g.online)
        secrets.SystemRandom().shuffle(teams)
        for team in teams:
            view = g.view(team)
            view["remaining"] = remaining
            if phase == "buzz":
                view["image"] = ""
            batch.append((team,g.online[team], json.dumps(view,ensure_ascii=False),g.delivery(view)))
        async def push(team, ws, text, row):
            try:
                async with asyncio.timeout(2):
                    if g.rev == rev:
                        g.released[team] = rev
                        row.update(status="sending", send_ms=g.ms())
                        await ws.send(text)
                        row.update(status="sent", sent_ms=g.ms())
                    else:
                        row["status"]="superseded"
            except (TimeoutError, WebSocketException) as exc:
                row.update(status="failed", failed_ms=g.ms(), error=type(exc).__name__)
                await ws.close()
        await asyncio.gather(*(push(*item) for item in batch))
        if phase=="judge" and g.rev==rev and len(g.online)==2 and g.pending["type"]=="timeout":
            g.judge("wrong")
            continue
        if phase=="result" and g.rev==rev and (len(g.online)==2 or g.number==len(PLAN)):
            g.judge("next")
            continue
        if phase in END:
            g.sent_end.set()
            return
        # Timers can wake before the monotonic deadline. A wakeup isn't a new snapshot.
        while g.rev == rev:
            g.tick()
            if g.rev != rev:
                break
            try:
                await asyncio.wait_for(event.wait(), g.remaining() if g.frozen is None else None)
            except TimeoutError:
                continue


async def link(g, team):
    port = g.ports[team]
    while g.phase not in END:
        try:
            async with AgentConnection(f"ws://{endpoint(port)}/play",proxy=None,
                    compression=None,open_timeout=3,close_timeout=1,ping_interval=4,
                    ping_timeout=4,max_size=256000,subprotocols=["lmfs.v1"]) as ws:
                if ws.subprotocol != "lmfs.v1":
                    raise ValueError("protocol")
                if g.phase in END:
                    return
                g.tick()
                g.online[team] = ws
                if len(g.online)==2 and g.frozen is not None:
                    g.deadline = time.monotonic()+g.frozen
                    g.frozen = None
                g.record("join", team=team)
                try:
                    async for raw in ws:
                        m = json.loads(raw)
                        g.tick()
                        if not isinstance(m,dict) or m.get("rev")!=g.rev or g.released.get(team)!=g.rev:
                            await ws.send(json.dumps({"error":"stale"}))
                            continue
                        if m.get("action")=="received" and g.phase=="preview":
                            if len(g.online)==2:
                                g.acknowledge(team)
                            continue
                        try:
                            g.play(team,m.get("action"),m.get("value"))
                            if g.phase=="judge" and g.card.kind=="code":
                                rev=str(g.rev)
                                g.check_rev=rev
                                g.checks[rev]={"status":"running"}
                                async def grade(key,source,reference):
                                    g.checks[key]=await checks.run(source,reference)
                                job=asyncio.create_task(grade(rev,g.pending["text"],g.card.reference))
                                g.jobs.add(job)
                                job.add_done_callback(g.jobs.discard)
                        except ValueError as e:
                            await ws.send(json.dumps({"error":str(e)}))
                finally:
                    g.online.pop(team,None)
                    if g.phase not in END:
                        g.tick()
                        if g.phase in ("preview","buzz"):
                            g.receipts.clear()
                            g.phase_to("sync_error")
                            g.record("sync_error")
                        elif g.deadline is not None and g.frozen is None:
                            g.frozen = g.remaining()
                        g.record("leave",team=team)
        except (OSError,TimeoutError,WebSocketException,ValueError,RecursionError):
            pass
        await asyncio.sleep(1)


async def supervise(g):
    links = [asyncio.create_task(link(g,t)) for t in TEAMS]
    try:
        await dispatch(g)
    finally:
        for task in links:
            task.cancel()
        await asyncio.gather(*links,return_exceptions=True)


def install(app, admin):
    games = {}
    bank=runtime.bank_name()

    presence = app.state.presence = {}

    @app.post("/api/agent-presence")
    async def announce(request: Request, port: int):
        # No IP in the request body. Only the TCP peer can advertise its own port.
        if not automatic_agents() or request.headers.get("X-LMFS-Agent")!="1" or not request.client:
            raise HTTPException(403,"未启用自动报到")
        try:
            ip = ipaddress.IPv4Address(request.client.host)
        except ValueError:
            raise HTTPException(403,"需要内网 IPv4") from None
        if not any(ip in n for n in PRIVATE_NETS) or not 1024<=port<=65535 or port not in agent_ports():
            raise HTTPException(403,"请使用课程内网和指定的智能体端口")
        networks, local = address_scope(request)
        if str(ip) in local or any(n.prefixlen<31 and ip in (n.network_address,n.broadcast_address) for n in networks):
            raise HTTPException(403,"此地址不可用")
        now=time.monotonic()
        for key in [k for k,end in presence.items() if end<=now]:
            del presence[key]
        key=(str(ip),port)
        if key not in presence and (len(presence)>=2048 or sum(h==str(ip) for h,_ in presence)>=128):
            raise HTTPException(429,"报到数量已达上限")
        presence[key]=now+60
        return {"address":f"{ip}:{port}", "ttl":60}

    reservations = {}
    attempts = deque()

    def throttle(request):
        if not runtime.public():
            return
        now = time.monotonic()
        while attempts and now - attempts[0][0] >= 60:
            attempts.popleft()
        client = request.client.host if request.client else ""
        if len(attempts)>=120 or sum(host==client for _,host in attempts)>=20:
            raise HTTPException(429,"连接尝试过于频繁，请稍后重试")
        attempts.append((now,client))

    def clean():
        for mid,g in list(games.items()):
            if g.phase in END and time.time()-g.events[-1]["at"]>1800:
                games.pop(mid)

    @contextmanager
    def reserve(request,ports):
        clean()
        seat=request.state.seat
        active=[g for g in games.values() if g.phase not in END]
        used={addr for g in active for addr in g.ports.values()}
        if seat in reservations or any(g.owner==seat for g in active):
            raise HTTPException(409,"本页已有对局，请刷新恢复")
        if len(active)+len(reservations)>=int(os.getenv("ARENA_MAX_MATCHES","16")):
            raise HTTPException(409,"并发对局已满")
        for pair in reservations.values():
            used.update(pair.values())
        if used.intersection(ports.values()):
            raise HTTPException(409,"智能体已被其他对局占用")
        throttle(request)
        reservations[seat]=ports
        try:
            yield
        finally:
            reservations.pop(seat,None)

    def get(mid,request):
        if mid not in games or games[mid].owner != request.state.seat:
            raise HTTPException(404, "当前席位无此对局")
        game=games[mid]
        game.tick()
        return game

    @app.get("/", include_in_schema=False)
    async def page():
        return FileResponse(ROOT/"static/pk.html")

    @app.post("/pk/check", dependencies=[Depends(admin)])
    async def check(request: Request, data: Ports):
        ports = data.checked(request)
        with reserve(request,ports):
            return dict(zip(TEAMS,await asyncio.gather(*(probe(p) for p in ports.values()))))

    @app.get("/pk", dependencies=[Depends(admin)])
    async def current(request: Request):
        clean()
        mid=next((m for m in reversed(games) if games[m].owner==request.state.seat),None)
        info = dict(bank=bank,id=mid)
        if remote_agents():
            info["address_hint"] = scope_hint(request)
        return info

    @app.post("/pk/connect", dependencies=[Depends(admin)])
    async def connect_teams(request: Request, data: ConnectSetup):
        ports=data.ports.checked(request)
        with reserve(request,ports):
            status=await asyncio.gather(*(probe(p) for p in ports.values()))
            if not all(status):
                missing="、".join(t for t,ok in zip(TEAMS,status) if not ok)
                raise HTTPException(409,missing+" 队服务未启动或正忙，请检查智能体端口")
            return launch(data,ports,request.state.seat)

    @app.post("/pk/{mid}/generate", dependencies=[Depends(admin)])
    async def draw_questions(request: Request, mid: str,rev: int):
        g=get(mid,request)
        if getattr(g,"generating",False) or g.phase!="lobby" or g.ready or g.rev!=rev or len(g.online)!=2:
            raise HTTPException(409,"请在双方在线且尚未出题时生成题目")
        g.generating=True
        seed=secrets.randbits(64)
        try:
            setup=await asyncio.to_thread(generate,seed,bank,g.view("admin")["timing"])
        except Exception as exc:
            raise HTTPException(500,"抽题失败，请检查八类题库、分组索引及题图") from exc
        finally:
            g.generating=False
        if g.rev!=rev or g.ready or g.phase!="lobby":
            raise HTTPException(409,"状态已变化，请确认对局")
        g.setup=setup
        g.ready=True
        g.seed=str(seed)
        g.record("generated")
        return g.view("admin")

    @app.get("/pk/{mid}/export", dependencies=[Depends(admin)])
    async def export(request: Request, mid: str):
        g=get(mid,request)
        if g.phase in END and not g.sent_end.is_set():
            try:
                await asyncio.wait_for(g.sent_end.wait(), 3)
            except TimeoutError:
                pass
        return dict(id=mid,seed=g.seed,audit=dict(g.audit,code_checks=g.checks,dispatch_complete=g.sent_end.is_set()),**g.view("admin"),
                    questions=[c.model_dump() for c in g.setup.cards[:g.number]] if g.ready else [])

    @app.post("/pk", dependencies=[Depends(admin)])
    async def create(request: Request, data: MatchSetup):
        if runtime.public():
            raise HTTPException(403,"在线练习仅支持内置题目")
        ports=data.ports.checked(request)
        with reserve(request,ports):
            try:
                await asyncio.to_thread(prepare, data.cards)
            except ValueError as e:
                raise HTTPException(422, str(e))
            return launch(data,ports,request.state.seat)

    def launch(data,ports,owner):
        mid = secrets.token_hex(8)
        g = games[mid] = Game(data)
        g.owner=owner
        g.ports = ports
        if not g.ready:g.bank=bank
        async def monitor():
            while g.phase not in END:
                await asyncio.sleep(15)
                if time.time()-(g.events[-1]["at"] if g.events else g.created)>1800:
                    g.judge("abort")
        watchdog=asyncio.create_task(monitor())
        app.state.links.add(watchdog)
        watchdog.add_done_callback(app.state.links.discard)
        task = asyncio.create_task(supervise(g))
        task.add_done_callback(lambda _:watchdog.cancel())
        app.state.links.add(task)
        task.add_done_callback(app.state.links.discard)
        return dict(id=mid)

    @app.get("/pk/{mid}", dependencies=[Depends(admin)])
    async def state(request: Request, mid: str, since: int = -1):
        g = get(mid,request)
        if since == g.rev:
            return dict(rev=g.rev, remaining=g.remaining(), paused=g.frozen is not None,
                        checks=g.checks.get(g.check_rev) if g.phase=="judge" else None)
        return g.view("admin")

    @app.post("/pk/{mid}/{action}", dependencies=[Depends(admin)])
    async def decision(request: Request, mid: str, action: str, rev: int):
        g = get(mid,request)
        if rev != g.rev:
            raise HTTPException(409, "状态已更新，请重新确认")
        try:
            if action=="next":raise ValueError("本题自动推进")
            g.judge(action)
        except ValueError as e:
            raise HTTPException(409, str(e))
        return g.view("admin")

