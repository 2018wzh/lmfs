"""Generate a matching, disabled-until-assigned A800 adapter without changing a rehearsed host launcher."""
from entrypoints import Z,a800,sha
from pathlib import Path
import tempfile,subprocess,sys,os,shutil,json
def generate(text):
    source=Z.parent/'v71/deployment'
    a=a800(text,(source/'launch_a800.py').read_text('utf8'))
    one='{"image":1,"video":0}'
    two='{"image":2,"video":0}'
    assert text.count(one)+text.count(two)==1
    if two in text:
        assert 'V82_ON'in text
        a=a.replace(one,two)
    compile(a,'launch_a800.py','exec')
    return a
def package(rt,out):
    source=Z.parent/'v71/deployment'
    out.mkdir(exist_ok=True)
    for n in ('a800_policy.py','test_a800.py'):shutil.copyfile(source/n,out/n)
    a=generate((rt/'launch.py').read_text('utf8'))
    (out/'launch_a800.py').write_bytes(a.encode())
    assert 'ASSIGNMENT: Grant | None = None'in (out/'a800_policy.py').read_text()
    proc=subprocess.run([sys.executable,'-B','-m','unittest','test_a800'],cwd=out,capture_output=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
    assert not proc.returncode and b'Ran 6 tests'in proc.stderr and proc.stderr.strip().endswith(b'OK'),proc.stderr[-500:]
    return dict(cpu_tests=6,launch_hash=sha(a.encode()),max_images=2 if '{"image":2' in a else 1,live=False,assigned=False)
if __name__=='__main__':
    with tempfile.TemporaryDirectory()as temp:
        root=Path(temp);rt=root/'runtime';dst=root/'deployment'
        rt.mkdir()
        shutil.copytree(Z/'native85/serving',rt/'serving')
        results={}
        for n in ('native85','native86'):
            shutil.copyfile(Z/n/'launch.py',rt/'launch.py')
            results[n]=package(rt,dst)
            assert results[n]['max_images']==2
        print(results)
        (Z/'native_shared_cpu.json').write_text(json.dumps(results,indent=2))
