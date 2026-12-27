"""Offline CPU regression, limited to local code, no bank access."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ARENA = PROJECT.parent / 'final-project-arena'
manifest = PROJECT/'reports/w9_v3_seal/manifest.sha256'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--integration', action='store_true',
                    help='Also run the project CPU tests and the loopback arena with mock backends.')
args = parser.parse_args()
with tempfile.TemporaryDirectory(dir=HERE) as d:
    root = Path(d)
    count = 0
    for line in manifest.read_text().splitlines():
        digest, rel = line.split()
        if rel.split('/')[0] not in ('contracts','harness','serving'):
            continue
        src = PROJECT/rel
        assert hashlib.sha256(src.read_bytes()).hexdigest() == digest, rel
        dest = root/rel
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(src,dest)
        count += 1
    print('Aligned Gen2 sources',count,flush=True)
    for name in ('launch.py','rehearse.py','test_reliability.py'):
        shutil.copyfile(HERE/name,root/name)
    env = dict(os.environ,PYTHONPATH=str(ARENA),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    subprocess.run(['git','apply','--no-index','-p0',str(HERE/'agent.patch')],cwd=root,check=True)
    tests = ['test_aliases','test_cast','test_events','test_health_fail_closed','test_wrong']
    subprocess.run([sys.executable,'-B','-m','unittest','-v',
                    *['test_reliability.Tests.'+t for t in tests]],cwd=root,env=env,check=True)
    if args.integration:
        suite = [
            'test_session_solvers.py', 'test_w9_modules.py', 'test_serving.py',
            'test_pk_server_and_arc_search.py', 'test_official_pk_integration.py',
        ]
        for rel in ['eval/eval_dev.py', *['tests/' + name for name in suite]]:
            (root/rel).parent.mkdir(exist_ok=True)
            shutil.copyfile(PROJECT/rel, root/rel)
        subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                        '--tb=short', 'tests'], cwd=root, env=env, check=True)
