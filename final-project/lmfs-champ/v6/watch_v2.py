"""Record time, resource use, job progress and stall hints. Never launch or kill a job."""
import datetime
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
TZ=datetime.timezone(datetime.timedelta(hours=8))
END=datetime.datetime(2026,12,25,22,tzinfo=TZ)
def summarize(d):
    out={'phase':'waiting'}
    for name in ('train','merge','eval','launcher','matches','bench','specialties','check'):
        f=d/(name+'.log')
        if not f.is_file():continue
        if f.stat().st_mtime<out.get('mtime',0):continue
        out['phase']=name
        out['mtime']=f.stat().st_mtime
        with f.open('rb') as h:
            h.seek(max(0,f.stat().st_size-10000))
            data=h.read().decode('utf8',errors='ignore')
        if name=='train':
            for l in reversed(data.splitlines()):
                if not l.startswith('{'): continue
                try:x=json.loads(l)
                except ValueError: continue
                if isinstance(x,dict) and 'step' in x:
                    out.update({k:x[k] for k in ('step','loss','seconds','grad_norm','elapsed') if k in x})
                    break
        if name=='eval':
            lines=[l for l in data.splitlines() if l.startswith('Dev submitted')]
            if lines:out['cards']=lines[-1].split()[-1]
    s=d/'dev28/dev_v41_summary.json'
    if s.exists():
        try:
            q=json.loads(s.read_text())
            if not q['calib_requests'] and not q['locked_holdout_requests'] and q['total']==448 and q['snapshot']=='local_bank_sha256':
                out['score']=round(q['final_points'],4)
        except (ValueError,KeyError):pass
    status=d/'exit'
    if status.exists():
        out['phase']='done' if status.read_text().startswith('done 0 ') else 'failed'
        if (d/'measure.exit').exists() and (d/'measure.exit').read_text().startswith('done 0 '):
            out['phase']='recovered'
    else:
        pid=(d/'pid').read_text().strip()
        if pid.isdigit() and not Path('/proc',pid).is_dir():out['phase']='lost'
        out['idle_seconds']=int(time.time()-out.get('mtime',time.time()))
    return out

def capture():
    d={'at':datetime.datetime.now(TZ).isoformat(timespec='seconds'),'GiB_free':round(shutil.disk_usage(ROOT).free/(2**30),1)}
    try:d['gpu']=subprocess.check_output(['nvidia-smi','-i','0,1','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],timeout=12,text=True).splitlines()
    except Exception as e:d['gpu_error']=type(e).__name__
    d['stages']={}
    for f in sorted(ROOT.glob('*/pid')):
        if f.is_symlink() or f.parent.is_symlink():continue
        try:d['stages'][f.parent.name]=summarize(f.parent)
        except Exception as e:d['stages'][f.parent.name]={'phase':'monitor_error','error':type(e).__name__}
    d['notices']=[k for k,s in d['stages'].items() if s['phase'] in ('failed','lost','monitor_error') or s.get('idle_seconds',0)>900]
    return d

if __name__=='__main__':
    assert ROOT==Path('/sata/public/zhw/lmfs-v6')
    if '--once' in sys.argv:print(json.dumps(capture()));raise SystemExit
    with (ROOT/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while datetime.datetime.now(TZ)<END and not (ROOT/'watch_v2.stop').exists():
            try:
                state=capture()
                line=json.dumps(state,ensure_ascii=False)
                with (ROOT/'watch.jsonl').open('a') as fp:print(line,file=fp)
                (ROOT/'watch.tmp').write_text(line)
                (ROOT/'watch.tmp').replace(ROOT/'watch.json')
            except Exception as exc:print(type(exc).__name__,flush=True)
            time.sleep(120)
