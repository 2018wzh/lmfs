import tempfile,tarfile,shutil,sys,os
from pathlib import Path
import pytest
here=Path(__file__).resolve().parent
root=here.parents[1]
sprint=root.parent/'v6/sprint'
with tempfile.TemporaryDirectory(prefix='lmfs50-') as temp:
    rt=Path(temp)/'runtime'
    with tarfile.open(here/'w50rt.tgz') as t:
        t.extractall(temp,filter='data')
    for f in ('connect_agent.py','candidate.json','launch.py','start.sh'):
        shutil.copy(root/'runtime'/f,rt/f)
    shutil.copy(here/'w50solver.py',rt/'harness/solvers.py')
    sys.path.insert(0,str(rt))
    import harness,contracts,serving
    for pkg in (harness,contracts,serving):
        pkg.__path__=[str(rt/pkg.__name__)]
    os.environ.update(V8_DEFAULT='0',TEST_NATIVE=str(rt),Z7_IMPORT=str(rt))
    legacy=sorted(p for p in (sprint/'final7').glob('test_*.py') if p.stem!='test_native86')
    tests=[root/'tests'/f'test_{x}.py' for x in ('v8','w30_tempo','w40_v9','w43','w47','w50')]
    sys.exit(pytest.main(['-q','-p','no:cacheprovider','--tb=short',str(sprint/'tests'),*map(str,legacy+tests),str(root/'runtime/tests')]))


