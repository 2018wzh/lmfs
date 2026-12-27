"""CPU-only compact status snapshots, L40 checkout. Never reads a non-Dev evaluation."""
from pathlib import Path
import json,time,statistics,math,subprocess
def last(name):
    p=Path(name)
    return (p.read_text(errors='replace').strip().splitlines() or [''])[-1][:180] if p.exists() else ''
def summary(p):
    d=json.loads(p.read_text())
    assert d['snapshot']=='local_bank_sha256' and d['total']==448 and d['calib_requests']==d['locked_holdout_requests']==0
    return dict(points=d['final_points'],kinds={k:v['final_correct'] for k,v in d['by_kind'].items() if k!='object'},
        correct=sum(v['final_correct'] for k,v in d['by_kind'].items() if k!='object'),p95_ms=d['final_p95_ms'],
        errors400=d['http_400_count'],review=d['review'],empty=d['output_flags']['final_empty'])
d=dict(at=time.strftime('%Y-%m-%d %H:%M:%S %z'),phase=last('s1.log'),distill=last('opd.log'))
data=Path('s1_train.log').read_text(errors='replace')
r=[json.loads(x) for x in data.splitlines() if x.startswith('{"step"') and x.endswith('}')]
if r:
    d.update(step=r[-1]['step'],median_step=round(statistics.median(i['seconds'] for i in r[-24:]),2),
        window_loss=round(statistics.mean(i['loss'] for i in r[-24:]),4),finite=all(math.isfinite(i['loss']) and math.isfinite(i['grad_norm']) for i in r),
        epochs=r[-1]['epoch'],checkpoints=sorted(i.name for i in Path('full1').glob('checkpoint*')))
if 'Traceback' in data:d['train_error']=data[-300:]
for k in ['pilot','full1/e2','full1/e1']:
    p=Path(k)
    if (p/'dev28/dev_v41_summary.json').exists(): d[k]=summary(p/'dev28/dev_v41_summary.json')
    elif (p/'eval.log').exists():d[k]=last(p/'eval.log')
    elif (p/'merge.log').exists():d[k]=last(p/'merge.log')
d['gpu']=subprocess.check_output(['nvidia-smi','-i','0,1','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
print(json.dumps(d,ensure_ascii=False))
with open('status_history.jsonl','a') as f: print(json.dumps(d,ensure_ascii=False),file=f)
