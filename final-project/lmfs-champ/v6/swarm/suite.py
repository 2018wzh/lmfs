"""Run regression fixtures with our exact payload first in sys.path. Do not read assessment banks."""
import os,json,sys,shutil,subprocess,tempfile
from pathlib import Path
from build_trace import populate,D
src=D.parents[1]
arena=src.parent/'final-project-arena'
with tempfile.TemporaryDirectory(prefix='trace-qa-') as folder:
    work=Path(folder)
    root=work/'lmfs-champ'
    root.mkdir()
    populate(root)
    td=root/'tests'
    td.mkdir()
    # The project's broad contracts fixture loads non-Dev evaluation data. Do not collect it.
    for name in ('test_official_pk_integration','test_pk_server_and_arc_search','test_session_solvers','test_w9_modules','test_sandbox','test_serving'):
        shutil.copyfile(src/'tests'/(name+'.py'),td/(name+'.py'))
    for rel in ('contracts/build_split_manifest.py','contracts/lora_spec.py','eval/eval_dev.py'):
        (root/rel).parent.mkdir(exist_ok=True)
        shutil.copyfile(src/rel,root/rel)
    for rel in ('practice','dev_questions'):
        shutil.copytree(arena/rel,work/'final-project-arena'/rel,ignore=shutil.ignore_patterns('__pycache__'))
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(root),str(work/'final-project-arena'))),
        PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',LMFS_TRACE_DIR=str(work/'traces'),NO_PROXY='localhost,127.0.0.1')
    result=subprocess.run([sys.executable,'-B','-X','utf8','-m','pytest','-p','no:cacheprovider','-q','--tb=short','tests'],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace',timeout=210)
    print(result.stdout[-1570:])
    logs=sorted((work/'traces').glob('*.jsonl'))
    complete=[]
    for f in logs:
        events=list(map(json.loads,f.read_text('utf8').splitlines()))
        assert events[-1]['event']=='sealed' and events[-1]['complete']
        complete.append(len(events))
    print('Complete synthetic connection logs',len(logs),sum(complete))
    sys.exit(result.returncode)
