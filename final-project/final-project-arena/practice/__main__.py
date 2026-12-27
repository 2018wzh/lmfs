"""Run the practice judge locally or on a shared course server."""
import argparse
import os
import secrets
import uvicorn
from .app import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--public",action="store_true")
    parser.add_argument("--host",default="127.0.0.1")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口应在 1 到 65535 之间")
    os.environ["LMFS_PUBLIC_PRACTICE"]="1" if args.public else "0"
    key = secrets.token_urlsafe(32)
    app = create_app(admin_token=key)
    if args.public:print("共享开发题练习服务已启用")
    else:print(f"练习裁判链接（请勿分享） http://127.0.0.1:{args.port}/#access={key}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, workers=1, proxy_headers=False)


if __name__=="__main__":
    main()
