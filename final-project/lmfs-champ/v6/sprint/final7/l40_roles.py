"""Cold-start experiment and older-student role comparison. The five cancellation tests are untouched."""
from l40_trials import Z,D,ok,now,sha
from pathlib import Path
import sys,os,time,hashlib,zipfile,fcntl,subprocess,json,shutil
def setup():
    assert __debug__ and D==Path('/sata/public/zhw/lmfs-v6/sprint7') and ok()
    os.chdir(D)
    os.environ.update(TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',SPRINT_SHARED='4',SPRINT_QUESTIONS='2',PYTHONDONTWRITEBYTECODE='1')
    os.umask(0o077)
    source=Z/'worker_src.py'
    assert sha(source)=='4685a8c45faa8c274b78d9ea33a12e5186dbdaf5ceac4bd844d944527a2605e9'
    src=source.read_text().replace("HOUSE.name=='v71'","HOUSE.name=='final7'").replace("2026,12,25,21,0","2026,12,25,17,0")
    src=src.replace("'V71_','LMFS_'","'V71_','V72_','V73_','V74_','V75_','V76_','LMFS_'")
    src=src.replace('def now():',"""ARMS.update(review='V76_REVIEW',cases='V76_CASES',clues='V76_PICTURE',word='V76_RIDDLE',tails='V76_POEM',
            bias='V6_CAST_DEBIAS',detail='V76_CAST_DETAIL',confirm='V76_CAST_CONFIRM',numeric='V74_NUMERIC',objects='V74_OBJECTS')
def now():""")
    dest=Z/'worker_l77.py'
    compile(src,'worker_l77.py','exec')
    if not dest.exists():
        with dest.open('x')as f:f.write(src)
    assert dest.read_text()==src
    import worker_l77 as w
    assert w.LOCAL and w.HOUSE==D
    w.conf(0)
    roles=Z/'roles77.zip'
    assert sha(roles)=='a17f9abc5e2525434a9c12d95d43fb578d776cd535586414145c7e4d10cf2200'
    with zipfile.ZipFile(roles)as z:files={k:z.read(k)for k in z.namelist()}
    p='serving/backend.py'
    body=files[p].decode().replace('\r\n','\n')
    pin='        self.ready = True\n        return timings'
    assert body.count(pin)==1
    body=body.replace(pin,'''        # First single text decode can otherwise still be in JIT at the 80 ms cancellation point.
        async def prewarm():
            r=await self.generate(GenerationRequest("[RIDDLE]\\\\n一加一等于几？只写一个数。\\\\n"+ANSWER_TRIGGER,ignore_eos=True,max_tokens=24))
            if not r or len(r.token_ids)<1:raise RuntimeError("no prewarm token")
        await step("single_decode",prewarm)
        self.ready = True
        return timings''')
    body=body.replace('RIDDLE]\\\\n','RIDDLE]\\n').replace('一个数。\\\\n','一个数。\\n')
    compile(body,p,'exec');files[p]=body.encode()
    path=D/'l77warm'
    if not path.exists():
        path.mkdir()
        for k,b in files.items():
            target=path/k;assert target.resolve().is_relative_to(path)
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb')as f:f.write(b)
    assert all((path/k).read_bytes()==b for k,b in files.items())
    print(now(),'warmup digest',sha(path/p),flush=True)
    return w
def main():
    w=setup()
    base='arc,parallel,picture,cast,poem,riddle,facts,code,colors,exact'
    variants=[('ref',''),('roles',',numeric,objects,review,cases,tails,clues,word,confirm'),
            ('detail',',detail'),('bias',',bias'),('confirm',',confirm'),('code',',review,cases')]
    with (Z/'local0.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed,order in [(6101,variants),(6102,reversed(variants))]:
            for name,extra in order:
                for retry in range(3):
                    if not ok()or(Z/'l77.stop').exists():return
                    tag=f'z7w_{name}_{seed}_{retry}'
                    status=D/tag/'exit'
                    if not status.exists():
                        assert not (D/tag).exists()and not (D/(tag+'.log')).exists()
                        n=0
                        while n<5:
                            if not ok()or(Z/'l77.stop').exists():return
                            n=n+1 if w.idle(0)else 0
                            if n:print(now(),'idle',n,flush=True)
                            if n<5:time.sleep(30)
                        print(now(),'start',tag,flush=True)
                        with (D/(tag+'.log')).open('x')as log:
                            subprocess.run([sys.executable,'-B','-u','final7/worker_l77.py','run','0',tag,'l77warm',str(seed),base+extra],stdout=log,stderr=subprocess.STDOUT,timeout=2400)
                    if status.read_text().startswith('done 0 '):
                        r=json.loads((D/tag/'report.json').read_bytes());assert len(r['metadata']['cancel_pressure'])==5
                        print(now(),'complete',tag,r['summary']['final_points'],flush=True);break
                    text=(D/tag/'eval.log').read_text()
                    assert 'Cancellation pressure test failed'in text and "'generation_token_delta': 0.0"in text and 'Dev submitted'not in text
                    print(now(),'startup failed',tag,flush=True)
                else:raise RuntimeError('unstable host')
    print(now(),'done',flush=True)
if __name__=='__main__':main()
