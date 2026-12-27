"""Own one localhost vLLM server on physical L40 GPU 0, and clean up its process group."""
from __future__ import annotations
import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

MODEL = "/data/lmfs2026/base-models/Qwen3.5-4B-Base"
TEMPLATE = Path(__file__).with_name("raw_image_template.jinja")


def command(port: int, model: str = MODEL, max_model_len: int = 8192):
    return [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model, "--host", "127.0.0.1", "--port", str(port),
            "--dtype", "bfloat16", "--max-model-len", str(max_model_len), "--gpu-memory-utilization", "0.8",
            "--no-enable-prefix-caching", "--mm-processor-cache-gb", "0",
            "--limit-mm-per-prompt", '{"image":1,"video":0}',
            "--chat-template", str(TEMPLATE.resolve()), "--chat-template-content-format", "openai"]


def gpu_mib():
    return int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.used","--format=csv,noheader,nounits"], text=True).strip())


class Server:
    def __init__(self, port, logfile, model=MODEL, max_model_len=8192):
        self.port, self.logfile, self.model = port, Path(logfile), model
        self.max_model_len = max_model_len
        self.process = None
        self.startup_s = None

    async def __aenter__(self):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
            raise RuntimeError("L40 GPU 0 must be explicitly selected")
        if Path(sys.prefix).name != ".venv-vllm":
            raise RuntimeError("Launch only from .venv-vllm")
        if gpu_mib() > 40:
            raise RuntimeError("L40 GPU 0 is occupied")
        env = os.environ.copy()
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        start = time.perf_counter()
        self.logfile.parent.mkdir(parents=True, exist_ok=True)
        with self.logfile.open("w", encoding="utf8") as log:
            self.process = subprocess.Popen(command(self.port,self.model,self.max_model_len), stdout=log, stderr=subprocess.STDOUT,
                                            env=env, start_new_session=True)
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}",trust_env=False,timeout=2) as client:
                while time.perf_counter()-start < 600:
                    if self.process.poll() is not None:
                        raise RuntimeError(f"vLLM exited: {self.process.returncode}")
                    try:
                        response=await client.get("/health")
                        if response.status_code==200:
                            self.startup_s=time.perf_counter()-start
                            return self
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(1)
            raise TimeoutError("vLLM startup deadline exceeded")
        except BaseException:
            await self.__aexit__(None,None,None)
            raise

    async def __aexit__(self,*_):
        if self.process is not None:
            try:
                os.killpg(self.process.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.to_thread(self.process.wait,15)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid,signal.SIGKILL)
                await asyncio.to_thread(self.process.wait)
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for _ in range(30):
            if gpu_mib()<=40:
                return
            await asyncio.sleep(1)
        raise RuntimeError("L40 GPU 0 did not return to idle after server cleanup")


if __name__ == "__main__":
    async def main():
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument("--port",type=int,default=8000)
        parser.add_argument("--log",type=Path,default=Path("vllm.log"))
        parser.add_argument("--max-model-len",type=int,default=8192)
        args=parser.parse_args()
        async with Server(args.port,args.log,max_model_len=args.max_model_len):
            await asyncio.Event().wait()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
