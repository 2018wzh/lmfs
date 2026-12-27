"""Build an experimental overlay, keeping the fix04 runtime and snapshots untouched."""
from pathlib import Path
import sys, tempfile, shutil, json, hashlib,zipfile,subprocess
from pack import build,D
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def once(path,old,new):
    s=path.read_text('utf8')
    assert s.count(old)==1
    path.write_bytes(s.replace(old,new).encode())
def patch_solver(path):
    content=path.read_text('utf8').splitlines(keepends=True)
    patch=(D/'partial_math/solvers.patch').read_text('utf8').splitlines(keepends=True)
    assert patch[0].strip()=='--- a/runtime/harness/solvers.py' and patch[1].strip()=='+++ b/runtime/harness/solvers.py'
    text=''.join(content)
    changes=''.join(patch[2:]).split('@@ -')
    for part in changes[1:]:
        lines=part.splitlines(keepends=True)[1:]
        assert all(x[0] in ' +-' for x in lines)
        before=''.join(x[1:] for x in lines if x[0] in ' -')
        after=''.join(x[1:] for x in lines if x[0] in ' +')
        assert text.count(before)==1
        text=text.replace(before,after)
    assert text.count('from harness.math_tail import collect')==1
    path.write_bytes(text.encode())
if __name__=='__main__':
    tag=sys.argv[1]
    assert tag in ('fix05','fix06')
    assert not (D/(tag+'.zip')).exists()
    assert sha(D/'fix04.zip')=='2ed913757ce0de6b312212716248e3c63deaf4e92ddabb2411857d5cca8249a4'
    assert sha(D/'worker.py')=='b94071e217f161f8cfa7d21d760e709f749e3219aa311ba594501c10b4be10f0'
    w=D/('worker_'+tag+'.py')
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        with zipfile.ZipFile(D/'fix04.zip') as z:z.extractall(root)
        assert sha(root/'sprint_eval.py')==sha(D/'sprint_eval.py')
        patch_solver(root/'harness/solvers.py')
        shutil.copyfile(D/'partial_math/math_tail.py',root/'harness/math_tail.py')
        once(root/'launch.py',"'V7_OBJECT_EARLY','V6_NUMERIC_VOTE'","'V7_OBJECT_EARLY','V6_NUMERIC_VOTE','V7_MATH_TAIL','V7_MATH_MAIN224'")
        shutil.copyfile(D/'worker.py',w)
        once(w,"facts='V7_MATH_FACTS')","facts='V7_MATH_FACTS',tail='V7_MATH_TAIL',main224='V7_MATH_MAIN224')")
        compile(w.read_bytes(),w.name,'exec')
        signature=build(root,tag)
        a,b=[json.loads((D/(name+'_files.json')).read_text()) for name in ('fix04',tag)]
        assert set(a)<set(b)
        assert {k for k in b if b[k]!=a.get(k)}=={'harness/math_tail.py','harness/solvers.py','launch.py'}
        print(json.dumps({tag:signature,'worker':sha(w)}))
