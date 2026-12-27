"""Read-only snapshots of this campaign. Never submits work. Exits at the agreed freeze."""
import datetime,fcntl,json,os,subprocess,time
from pathlib import Path
D=Path(__file__).resolve().parent
assert D.name=='sprint7' and D.parent.name in ('v6_review_1224','lmfs-v6')
G=D.parent.name=='v6_review_1224'
slots='4,5' if G else '0,1'
tz=datetime.timezone(datetime.timedelta(hours=8))
freeze=datetime.datetime(2026,12,25,22,0,tzinfo=tz).timestamp()
def head(p):
    if not p.exists():return None
    return p.read_text('utf8',errors='replace')[:64].splitlines()[0] if p.stat().st_size else ''
def snapshot():
    try:
        info=subprocess.check_output(['nvidia-smi','-i',slots,'--query-gpu=index,memory.used,utilization.gpu',
                                       '--format=csv,noheader,nounits'],timeout=7,text=True)
        devices=[[int(x) for x in line.split(',')] for line in info.splitlines()]
    except (subprocess.SubprocessError,ValueError):devices=[]
    runs={}
    now=time.time()
    for p in sorted(D.glob('*/recipe.json')):
        r=p.parent
        state=head(r/'exit')
        a={'exit':state}
        if state and state.startswith('done 0 ') and (r/'report.json').exists():
            s=json.loads((r/'report.json').read_text())['summary']
            a.update(score=round(s['final_points'],4),timeouts=s['error_tag_counts'].get('TIMEOUT',0),
                     errors=s['error_tag_counts'].get('BACKEND_ERROR',0),bad_http=s['http_400_count'])
        elif not state:
            pid=head(r/'pid')
            f=r/'eval.log'
            a.update(live=bool(pid and Path('/proc',pid).exists()),idle_s=int(now-f.stat().st_mtime) if f.exists() else None)
        runs[r.name]=a
    live={d.name:head(d/'exit') for d in D.parent.glob('protocol_*') if d.is_dir()}
    for d in D.glob('hbm*/summary.json'):live[d.parent.name]=head(d.parent/'exit')
    return dict(at=datetime.datetime.now(tz).isoformat(timespec='seconds'),gpus=devices,runs=runs,protocols=live)
if __name__=='__main__':
    os.umask(0o077)
    lock=(D/'sprint_observer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while time.time()<freeze and not (D/'stop').exists() and not (D/'sprint_observer.stop').exists():
        try:
            report=snapshot()
            buf=json.dumps(report,separators=(',',':'))+'\n'
            with (D/'observations.jsonl').open('a') as f:f.write(buf)
            p=D/'observer.tmp'
            p.write_text(buf)
            p.replace(D/'observer.json')
        except Exception as e:print(type(e).__name__,int(time.time()),flush=True)
        time.sleep(min(120,max(0,freeze-time.time())))
