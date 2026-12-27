"""Dedicated shared A800 launcher. Inert until separately packaged and authorized."""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import httpx
from a800_policy import authorize, prepare, settings as shared_settings

HERE = Path(__file__).resolve().parents[1] / "runtime"
sys.path.insert(0, str(HERE))
from launch import MODEL, ROOT, URL, cleanup, wait_ready


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--quota-bytes", type=int, required=True)
    parser.add_argument("--peak", type=int, choices=(2,3,4), default=4)
    parser.add_argument("--confirm-shared", action="store_true", required=True)
    args = parser.parse_args()
    authorize(args, os.environ)
    host = os.getenv('PK_HOST', '127.0.0.1')
    judge = []
    if host != '127.0.0.1':
        if host != '0.0.0.0' or not os.getenv('JUDGE_IP'):
            parser.error('External use requires PK_HOST=0.0.0.0 and JUDGE_IP')
        judge = ['--judge-ip', str(ipaddress.IPv4Address(os.environ['JUDGE_IP'])),
                 '--judge-port', os.getenv('JUDGE_PORT','8080')]
    os.chdir(HERE)
    for name in tuple(os.environ):
        if name.startswith(("V6_", "V7_", "V71_")):
            del os.environ[name]
    options = {'V6_ARC_RULES': '2', 'V6_BALANCED_CAST': '1', 'V6_CODE_TESTS': '1', 'V6_MATH_SINGLE': 'guard', 'V6_MATH_VIEWS': '1', 'V6_POEM_EARLY': '0', 'V6_POEM_REVERSE': '1', 'V6_POEM_WIDTH': '3', 'V6_VERSE_MODE': 'title'}
    metadata = json.loads((HERE/'candidate.json').read_text('utf8'))
    extras={'V71_FLEX','V71_IMAGES','V71_ARC_CHECK','V71_EXACT',
            'V7_ARC_BATCH','V7_ARC_EXTRA','V7_CAST_ALT','V7_CODE_ALT','V7_PICTURE_ALT',
            'V7_RIDDLE_ALT','V7_MATH_ALT','V7_MATH_FACTS','V7_POEM_ALT','V7_OBJECT_EARLY','V6_NUMERIC_VOTE'}
    settings=metadata['settings']
    if any(settings.get(k)!=v for k,v in options.items()) or any(
            k not in options and (k not in extras or v!='1') for k,v in settings.items()):
        raise RuntimeError('Unrecognized evaluation recipe')
    options.update(settings)
    options['V6_POEM_TOKENIZER'] = str(MODEL)
    os.environ.update(options)
    os.environ.update(shared_settings(args))
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      PYTHONPATH=str(HERE), PYTHONUNBUFFERED='1', VLLM_NO_USAGE_STATS='1')
    ports = [int(os.getenv('PK_PORT','18101'))]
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
        if name == 'vllm':
            cmd, profile = prepare(args, os.environ, cmd)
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
        while True:
            for p in children:
                if p.poll() is not None:
                    raise RuntimeError(f'process {p.pid} stopped: {p.returncode}')
            time.sleep(.25)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        cleanup(children)


if __name__ == '__main__':
    main()
