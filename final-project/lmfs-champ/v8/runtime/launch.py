"""Linux, one production agent by default or two local agents with --dev."""
import argparse
import json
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
    for name in tuple(os.environ):
        if name.startswith(("V6_", "V7_", "V71_", "V72_", "V73_", "V74_", "V75_", "V76_", "V77_", "V78_", "V80_", "V81_", "V82_")):
            del os.environ[name]
    options = {'V6_ARC_RULES': '2', 'V6_BALANCED_CAST': '1', 'V6_CODE_TESTS': '1', 'V6_MATH_SINGLE': 'guard', 'V6_MATH_VIEWS': '1', 'V6_POEM_EARLY': '0', 'V6_POEM_REVERSE': '1', 'V6_POEM_WIDTH': '3', 'V6_VERSE_MODE': 'title'}
    metadata = json.loads((HERE/'candidate.json').read_text('utf8'))
    extras={'V82_ON','V82_VIEW','V82_TEXT','V82_LONG','V82_PICK','V82_WIDE','V81_RELATION','V80_ORDER','V80_RECALC','V80_BOTH','V78_EVIDENCE','V76_CAST_DETAIL','V76_CAST_CONFIRM','V76_REVIEW','V76_CASES','V76_PICTURE','V76_RIDDLE','V76_POEM','V6_CAST_DEBIAS','V74_NUMERIC','V74_OBJECTS','V74_MINIMUM','V74_READER','V72_FIXED','V72_ORIGINAL','V71_FLEX','V71_IMAGES','V71_ARC_CHECK','V71_EXACT',
            'V7_ARC_BATCH','V7_ARC_EXTRA','V7_CAST_ALT','V7_CODE_ALT','V7_PICTURE_ALT',
            'V7_RIDDLE_ALT','V7_MATH_ALT','V7_MATH_FACTS','V7_POEM_ALT','V7_OBJECT_EARLY','V6_NUMERIC_VOTE'}
    settings=metadata['settings']
    if any(settings.get(k)!=v for k,v in options.items()) or any(
            k not in options and (k not in extras or v!='1') for k,v in settings.items()):
        raise RuntimeError('Unrecognized evaluation recipe')
    options.update(settings)
    options['V6_POEM_TOKENIZER'] = str(MODEL)
    os.environ.update(options)
    os.environ.setdefault('LMFS_SHARED','1')
    os.environ.setdefault('LMFS_MAX_ACTIVE','4')
    os.environ.setdefault('LMFS_QUOTA_BYTES','20000000000')
    os.environ.setdefault('LMFS_BATCH_TOKENS','4096')
    gpu=os.getenv('LMFS_L40_SLOT','0')
    allowed={'0':'GPU-7680f438-f96d-00f7-766d-b0787597d204','1':'GPU-7ea835ed-bf5d-b1d1-ec4d-04d44effb0a2'}
    if gpu not in allowed:raise RuntimeError("Unknown slot")
    device=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if device!=allowed[gpu]:
        raise RuntimeError("Unassigned GPU")
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      PYTHONPATH=str(HERE), PYTHONUNBUFFERED='1', VLLM_NO_USAGE_STATS='1')
    if subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=name','--format=csv,noheader'],text=True).strip() != 'NVIDIA L40':
        raise RuntimeError("Unexpected device")
    used, util = map(int, subprocess.check_output([
        'nvidia-smi', '-i', gpu, '--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True).split(','))
    if used > 40 or util:
        raise RuntimeError('GPU busy')
    ports = [18101,18102] if args.dev else [int(os.getenv('PK_PORT','18101'))]
    for port in [18084, *ports]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1' if port == 18084 else host, port))
    out = ROOT / time.strftime('agent-%Y%m%d-%H%M%S')
    out.mkdir(mode=0o700)
    trace = out / 'decision-traces'
    trace.mkdir(mode=0o700)
    os.environ.update(LMFS_TRACE_DIR=str(trace), LMFS_TRACE_WEIGHT=metadata['weights_sha256'],
                      LMFS_TRACE_POLICY=metadata['policy'])
    children = []

    def start(name, cmd):
        if name == 'vllm' and os.getenv('LMFS_SHARED') == '1':
            from serving.shared_profile import from_environment
            total = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.total',
                                             '--format=csv,noheader,nounits'],text=True).strip()
            cmd, profile = from_environment(cmd,int(total))
            (out/'shared_profile.json').write_text(json.dumps(profile,indent=2))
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
        from serving.backend import lora_args
        vllm = start('vllm', ['-m','vllm.entrypoints.openai.api_server','--model',str(MODEL),
            '--served-model-name','team-model','--host','127.0.0.1','--port','18084',
            '--dtype','bfloat16','--max-model-len','8192','--gpu-memory-utilization','0.80',
            '--no-enable-prefix-caching','--mm-processor-cache-gb','0',
            '--limit-mm-per-prompt','{"image":2,"video":0}',
            '--chat-template',str(HERE/'serving/raw_image_template.jinja'),
            '--chat-template-content-format','openai',*lora_args()])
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
