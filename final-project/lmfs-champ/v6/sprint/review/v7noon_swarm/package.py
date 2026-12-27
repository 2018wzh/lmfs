"""Bundle a standalone review, verify all links and regenerate the analysis after extraction."""
from index_cases import *
from zipfile import ZipFile,ZIP_DEFLATED
import tempfile,subprocess,os
from sanity import verify_release
def create():
    verify_release()
    title='V7_SWARM_REVIEW'
    reports=[ROOT/(title+ext) for ext in ('.md','.html','.csv')]
    reports+=[p for p in D.iterdir() if p.suffix in ('.md','.py','.json','.in')and p.name!='code_schema.py']
    reports+=[F/f'atlas{n}{ext}' for n in range(1,4) for ext in ('.json','.jsonl.gz')]
    reports+=[F/n for n in ('roundnoon.json','roundnoon_runs.json','FROZEN_NOON.json','release_comparison.json','v7finalnoon_result.json','audit_noon.json','audit_noon.py','practice_native.json')]
    reports+=[F/'native85'/'harness'/n for n in ['native_turn.py','native_gate.py','solvers.py','arc_search.py']]
    paths={p.resolve() for p in reports}
    files={}
    for p in paths:
        assert p.is_file() and p.is_relative_to(ROOT)
        tag=p.relative_to(ROOT).as_posix()
        raw=p.read_bytes()
        if p.suffix=='.md':
            def link(m):
                msg,addr=m.groups()
                assert not addr.startswith(('http','file:','/'))
                target=(p.parent/addr.partition('#')[0]).resolve()
                assert target.is_file() and target.is_relative_to(ROOT),addr
                if target in paths:return m.group()
                return msg+'（原工作区 '+target.relative_to(ROOT).as_posix()+'）'
            raw=re.sub(r'\[([^]\n]+)\]\(([^)\n]+)\)',link,raw.decode('utf8')).encode()
        if p.suffix=='.py':compile(raw,tag,'exec')
        if p.suffix=='.json':json.loads(raw)
        files[tag]=raw
    files['SHA256SUMS']=''.join(hashlib.sha256(b).hexdigest()+'  '+n+'\n' for n,b in sorted(files.items())).encode()
    with tempfile.TemporaryDirectory() as temp:
        t=Path(temp);z=t/'LMFS_V7_SWARM_REVIEW.zip'
        with ZipFile(z,'x',ZIP_DEFLATED,compresslevel=6)as out:
            for n,b in sorted(files.items()):out.writestr(n,b)
        with ZipFile(z)as arc:
            assert not arc.testzip() and len(arc.namelist())==len(files)
            arc.extractall(t/'copy')
        extracted=t/'copy'
        work=extracted/D.relative_to(ROOT)
        for command in [['index_cases.py'],['sanity.py','--analysis-only'],['publish.py'],['test_report.py']]:
            task=subprocess.run([sys.executable,'-B','-X','utf8',*command],cwd=work,capture_output=True,encoding='utf8')
            if task.returncode:raise RuntimeError(task.stderr)
            print(command[0],task.stdout.strip().splitlines()[-1],flush=True)
        for n,raw in files.items():assert (extracted/n).read_bytes()==raw,n
        for f in extracted.rglob('*.md'):
            for v in re.findall(r'\]\(([^)\n]+)\)',f.read_text(encoding='utf8')):
                fn,_,frag=v.partition('#')
                dest=(f.parent/fn).resolve()
                assert dest.is_relative_to(extracted) and dest.is_file()
                if fn.endswith('.html') and frag:assert frag in read('observations.json')
        out=ROOT/z.name
        if out.exists() and sha(out)!=sha(z):raise FileExistsError(out)
        if not out.exists():
            with out.open('xb')as fp:fp.write(z.read_bytes())
        print(len(files),'verified files',out.stat().st_size,sha(out))
if __name__=='__main__':
    assert __debug__
    create()
