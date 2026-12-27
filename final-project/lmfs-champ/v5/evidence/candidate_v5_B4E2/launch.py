"""Linux, one production agent by default or two local agents with --dev."""
import argparse
import ipaddress
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = HERE / 'model'
URL = 'http://127.0.0.1:18084'


def wait_ready(process, url, timeout, agent=False):
    deadline = time.monotonic() + timeout
    with httpx.Client(trust_env=False, timeout=1) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'{process.pid} exited during startup')
            try:
                r = client.get(url)
                if r.status_code == 200 and (not agent or (
                    r.text == 'ready' and r.headers.get('x-lmfs-agent') == '1')):
                    return
            except httpx.HTTPError:
                pass
            time.sleep(.5)
    raise TimeoutError(url)


def cleanup(children):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for child in reversed(children):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 12
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        if sig == signal.SIGTERM:
            time.sleep(1)
    print('cleanup', [(c.pid, c.poll()) for c in children], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.set_defaults(dev=False)
    args = parser.parse_args()
    host = '127.0.0.1' if args.dev else os.getenv('PK_HOST', '127.0.0.1')
    judge = []
    if host != '127.0.0.1':
        if host != '0.0.0.0' or not os.getenv('JUDGE_IP'):
            parser.error('External use requires PK_HOST=0.0.0.0 and JUDGE_IP')
        judge = ['--judge-ip', str(ipaddress.IPv4Address(os.environ['JUDGE_IP'])),
                 '--judge-port', os.getenv('JUDGE_PORT','8080')]
    os.chdir(HERE)
    os.environ.update(CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      PYTHONPATH=str(HERE), PYTHONUNBUFFERED='1', VLLM_NO_USAGE_STATS='1')
    if subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=name','--format=csv,noheader'],text=True).strip() != 'NVIDIA L40':
        raise RuntimeError("Unexpected device")
    used, util = map(int, subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True).split(','))
    if used > 50 or util:
        raise RuntimeError('GPU0 busy')
    ports = [18101,18102] if args.dev else [int(os.getenv('PK_PORT','18101'))]
    for port in [18084, *ports]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1' if port == 18084 else host, port))
    out = ROOT / time.strftime('agent-%Y%m%d-%H%M%S')
    out.mkdir()
    children = []

    def start(name, cmd):
        print(name, cmd, flush=True)
        with (out / (name + '.log')).open('w') as log:
            p = subprocess.Popen([sys.executable, '-B', *cmd], stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            children.append(p)
            return p

    def stop(sig, frame):
        raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, stop)
    try:
        vllm = start('vllm', ['-m','vllm.entrypoints.openai.api_server','--model',str(MODEL),
            '--served-model-name','team-model','--host','127.0.0.1','--port','18084',
            '--dtype','bfloat16','--max-model-len','8192','--gpu-memory-utilization','0.80',
            '--no-enable-prefix-caching','--mm-processor-cache-gb','0',
            '--limit-mm-per-prompt','{"image":1,"video":0}',
            '--chat-template',str(HERE/'serving/raw_image_template.jinja'),
            '--chat-template-content-format','openai'])
        wait_ready(vllm, URL+'/health', 600)
        with httpx.Client(trust_env=False, timeout=30) as client:
            r = client.post(URL+'/v1/completions', json=dict(model='team-model',
                prompt='1 + 1 =', max_tokens=4, temperature=0))
            r.raise_for_status()
            print('probe', r.json()['choices'][0]['text'], r.json()['usage'], flush=True)
        for port in ports:
            agent = start(str(port), ['-m','harness.pk_server','--host',host,*judge,
                '--port',str(port),'--backend-url',URL+'/v1/','--model','team-model',
                '--submit-margin-ms','300','--cast-temperature','2.394996992501495',
                '--arc-search-budget-s','4.0','--object-policy','adaptive_ef','--arc-cpu-solver',
                '--code-codet','--cast-ensemble','--smart-help','--help-if-free','--math-multi-calc'])
            wait_ready(agent, f'http://127.0.0.1:{port}/health', 30, True)
        print('ready', out, flush=True)
        runner = None
        while True:
            for p in children:
                if p.poll() is not None:
                    if p is runner and p.returncode == 0:
                        return
                    raise RuntimeError(f'process {p.pid} stopped: {p.returncode}')
            time.sleep(.25)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        cleanup(children)


if __name__ == '__main__':
    main()
