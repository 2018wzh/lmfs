"""Run the same temporary-fixture tests with the gated fix06 payload without changing the original."""
from pathlib import Path
import hashlib,os,sys,subprocess
D=Path(__file__).parent.resolve()
assert hashlib.sha256((D/'fix06.zip').read_bytes()).hexdigest()=='ba608b018629b7d74a03732c265b3507e6bbc5524b800368fc9fb52423c7c495'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',V7_MATH_TAIL='1',V7_MATH_MAIN224='1')
subprocess.run([sys.executable,'-B','-X','utf8','-m','pytest','-q','-p','no:cacheprovider','partial_math/test_math_tail.py'],env={k:v for k,v in env.items() if not k.startswith('V7')},cwd=D,check=True)
orig=(D/'suite.py').read_text('utf8')
base='    shutil.copytree(D/"runtime", root)'
assert orig.count(base)==1
swap="""    import zipfile
    with zipfile.ZipFile(D/'fix06.zip') as z:z.extractall(root)
    shutil.copyfile(D/'runtime/serving/launch_vllm.py',root/'serving/launch_vllm.py')"""
g={'__file__':str(D/'suite.py'),'__name__':'__main__'}
os.environ.update(env)
exec(compile(orig.replace(base,swap),str(D/'suite.py'),'exec'),g)
