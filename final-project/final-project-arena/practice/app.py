"""Human-judged multimodal arena."""
import asyncio
import hashlib
import hmac
from . import runtime
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from .pk import install

ROOT = Path(__file__).resolve().parents[1]


def create_app(*, admin_token: str | None = None):
    admin_key = admin_token or runtime.default_key()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not runtime.public() and len(admin_key) < 16:
            raise RuntimeError("裁判凭证至少需要 16 个字符")
        app.state.links = set()
        try:
            yield
        finally:
            tasks = list(app.state.links)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)

    app = FastAPI(title="LMFS 多模态竞技场", lifespan=lifespan)
    buckets: dict[bytes, deque] = {}

    async def token(authorization: str = Header(default="")):
        if runtime.public():return "practice"
        if not authorization.startswith("Bearer ") or len(authorization) > 512:
            raise HTTPException(401, "需要 Bearer Token")
        value = authorization[7:]
        if not value:
            raise HTTPException(401, "空 Token")
        return value

    def limit(value: str):
        now = time.monotonic()
        key = hashlib.sha256(value.encode()).digest()
        bucket = buckets.setdefault(key, deque())
        while bucket and bucket[0] <= now - 1:
            bucket.popleft()
        if len(bucket) >= 40:
            raise HTTPException(429, "每个凭证最多 40 请求/秒")
        bucket.append(now)
        if len(buckets) > 4096:
            for old in list(buckets):
                if not buckets[old] or buckets[old][-1] < now - 60:
                    del buckets[old]

    async def admin(request: Request, value: str = Depends(token)):
        if not runtime.public() and not hmac.compare_digest(value.encode(), admin_key.encode()):
            raise HTTPException(403, "需要管理员权限")
        seat = request.headers.get("X-Arena-Seat","")
        if not 32 <= len(seat) <= 128 or not seat.isascii():
            raise HTTPException(403, "请刷新裁判页面以初始化本席")
        request.state.seat = seat
        limit(value+seat)
        return "admin"

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "service": "lmfs-arena"}

    install(app, admin)
    app.mount("/", StaticFiles(directory=ROOT / "static"), name="ui")
    return app


app = create_app()
