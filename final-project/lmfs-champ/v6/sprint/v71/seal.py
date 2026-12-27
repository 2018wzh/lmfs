"""Copy only the validated model files once so the tested recipe can be restored without symlinks."""
import os,sys,hashlib,json,shutil
from pathlib import Path
from worker import HOUSE,sha,now
w=HOUSE.parent
m=HOUSE/'vh71/model'
assert m.is_dir() and not m.is_symlink()
weight='3064e7f22a0dbbb5a3beab3d0ca8a6f04f1f5c5cf36f5231a1a7f21b5fa77ca5'
assert shutil.disk_usage(w).free>60*2**30
d=w/'qualified_vh71'
assert not d.exists()
approved={}
for trial in ('vh71_live',):
    x=w/('candidate_v6_'+trial)
    y=w/('protocol_'+trial+'_recheck')
    assert (y/'exit').read_text().strip()=='done 0' and (x/'model').resolve()==m
    report=json.loads((y/'trace_summary.json').read_text())
    assert report['match_summary']['weights']==weight and report['events']['model_begin']==report['events']['model_end']
    files={name:h for h,name in [l.split('  ',1) for l in (x/'manifest.sha256').read_text().splitlines()] if name.startswith('model/')}
    if approved:assert approved==files
    approved=files
assert approved['model/model.safetensors']==weight and not any('adapter' in name for name in approved)
assert {p.name for p in m.iterdir()}=={Path(p).name for p in approved}
assert all(p.is_file() and not p.is_symlink() for p in m.iterdir())
d.mkdir(mode=0o700)
(d/'model').mkdir(mode=0o700)
for n,h in approved.items():
    p=m/Path(n).name
    dst=d/n
    assert dst.parent==d/'model' and not dst.exists()
    shutil.copyfile(p,dst)
    assert sha(dst)==h
    dst.chmod(0o400)
with (d/'manifest.sha256').open('x') as f:
    for n,h in sorted(approved.items()):
        print(h+'  '+n,file=f)
result=dict(time=now(),bf16=weight,files=len(approved),bytes=sum(p.stat().st_size for p in (d/'model').iterdir()),
            manifest_sha256=sha(d/'manifest.sha256'),standalone_model=True,compatible=['vh71_live',])
(d/'summary.json').write_text(json.dumps(result,indent=2))
print(result,flush=True)
