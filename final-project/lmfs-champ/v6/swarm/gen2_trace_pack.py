"""Extra protocol-only test of the same trace instrumentation on the authorized 5090 with Gen-2 weights."""
from pathlib import Path
import hashlib,tarfile,json,zipfile
from build_trace import D,FILES
ROOT=Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224')
V5=Path('/sata/public/zhw/lmfs-v5')
V6=V5.parent/'lmfs-v6'
GEN2='75488277eca1221350439ef588647e12b62850965e15fb22bf3c19f23b0fbef1'
MAIN='5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3'
def build():
    p=D/'gen2_trace_qa.zip'
    with zipfile.ZipFile(p,'x',zipfile.ZIP_DEFLATED) as z:
        for rel in FILES:
            b=(D/'overlay'/rel).read_bytes()
            if rel=='launch.py':
                s=b.decode()
                a=s.index('    gpu=os.getenv(')
                e=s.index('    if gpu not in allowed',a)
                s=s[:a]+"""    gpu=os.environ['LMFS_L40_SLOT']
    allowed={'4':'GPU-7b5daa81-aa14-2db9-e9b1-f097a3b79e9a'}
"""+s[e:]
                s=s.replace("'NVIDIA L40'","'NVIDIA GeForce RTX 5090'").replace('if used > 40','if used > 4')
                b=s.encode()
            z.writestr('candidate_v6_gen2_trace/'+rel,b)
        with tarfile.open(D.parents[0]/'../v5/live.tgz') as zref:
            b=zref.extractfile('live/rehearse.py').read()
        assert hashlib.sha256(b).hexdigest()=='a8fe81350d8c53f86035b22948942188110554f213028c97973af4a73ebe684f'
        z.writestr('support/live/rehearse.py',b)
        for rel in ('replay_clock.py','replay_audit.py','swarm/trace_check.py','swarm/accept_trace.py'):
            src=(D.parent/rel).read_text('utf8')
            src=src.replace(V6.as_posix(),ROOT.as_posix()).replace("W.parent/'lmfs-v5'","W/'support'").replace(MAIN,GEN2)
            assert '/sata/public/zhw/' not in src
            src=src.replace("slot in ('0','1')","slot=='4'").replace("tag=='p305t_trace2'","tag=='gen2_trace'")
            src=src.replace("parent_dev_score=meta['score']","profile='gen2_trace_only'")
            compile(src,rel,'exec')
            z.writestr(Path(rel).name,src.encode())
        z.write(D/'gen2_trace_run.sh','gen2_trace_run.sh')
    print(hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':build()
