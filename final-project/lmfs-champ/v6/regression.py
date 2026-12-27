"""Run the project unit and protocol probes against V6 imports, never a GPU or task bank."""
from pathlib import Path
import importlib, os, sys
HERE=Path(__file__).resolve().parent
engine=HERE/'engine'
base=HERE.parent
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(engine),str(base),str(base.parent/'final-project-arena')]
for pkg in ['contracts','serving','harness']:
    module=importlib.import_module(pkg)
    module.__path__=[str(engine/pkg),str(base/pkg)]
for mod in ['contracts.prompt_protocol','serving.backend','harness.session','harness.sandbox','harness.solvers',
            'harness.arc_search','harness.pk_server','harness.math_fusion','harness.cast_ensemble','harness.code_codet','harness.object_policy']:
    m=importlib.import_module(mod)
    assert Path(m.__file__).resolve().is_relative_to(engine)
import pytest
tests=[base/'tests'/('test_'+name+'.py') for name in (
    'calibration','object20','official_pk_integration','pk_server_and_arc_search','sandbox','session_solvers','w9_modules')]
tests += [engine/f for f in ('test_combined.py','test_engine.py','test_recall.py')]
raise SystemExit(pytest.main(['-p','no:cacheprovider','-q','--tb=short',*map(str,tests)]))
