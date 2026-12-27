"""Build signed-off teacher-free per-arm runtimes, with host launchers supplied separately."""
from pathlib import Path
import hashlib,json,zipfile,sys,tempfile
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'swarm'))
from build_trace import populate
def build(root,tag):
    blobs={}
    for folder in ['harness','serving','contracts']:
        for f in (root/folder).iterdir():
            if f.suffix not in ['.py','.jinja'] or f.name=='launch_vllm.py':continue
            blobs[f.relative_to(root).as_posix()]=f.read_bytes()
    for n in ['sprint_eval.py','launch.py','start.sh','candidate.json']:
        blobs[n]=((D if n=='sprint_eval.py' else root)/n).read_bytes()
    digest=lambda a:hashlib.sha256(a).hexdigest()
    for n,x in blobs.items():
        if n.endswith('.py'):compile(x,n,'exec')
    assert digest(blobs['contracts/prompt_protocol.py'])=='0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473'
    files={n:digest(b) for n,b in blobs.items()}
    (D/(tag+'_files.json')).write_text(json.dumps(files,indent=2),'utf8')
    with zipfile.ZipFile(D/(tag+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in sorted(blobs.items()):
            entry=zipfile.ZipInfo(n,date_time=(2026,12,24,10,0,0))
            z.writestr(entry,b,compress_type=zipfile.ZIP_DEFLATED)
    return digest((D/(tag+'.zip')).read_bytes())
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        populate(p)
        result={sys.argv[1]:build(D/'runtime',sys.argv[1]),'worker':hashlib.sha256((D/'worker.py').read_bytes()).hexdigest()}
        if not (D/'ref01.zip').exists():result['ref01']=build(p,'ref01')
        print(json.dumps(result))
