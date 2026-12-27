"""Collect aggregate evidence outside the immutable candidate."""
import json,hashlib,tarfile,socket,subprocess
from pathlib import Path
p=Path('live/run-20261224-021907')
q=Path('qualification')
s=json.load(open(p/'live_summary.json'))
s['model']='b4_run/e2/merged'
games=json.load(open(p/'report.json'))
assert len(games)==3 and all(m['health_ok'] for m in games)
s['no_buzz_kinds']=[c['kind'] for m in games for c in m['cards'] if c['counts'].get('no_buzz')]
s['actual_helps']=[m['used'] for m in games]
assert all(max(m['used'].values())<=2 for m in games)
logs='\n'.join((p/f'{a}.log').read_text() for a in [18101,18102])
s['stale']=logs.count('protocol_error stale')
s['other_errors']=logs.count('protocol_error ')-s['stale']
s['tracebacks']=logs.count('Traceback')
s['metrics']={l.split(':')[0][8:]:json.loads(l.split(': ',1)[1]) for l in (p/'matches.log').read_text().splitlines() if l.startswith('SUMMARY')}
s['code_gate']=s['metrics']['W9-D3']['gate_pass']
r=json.load(open(p/'cast_controls.json'))
s['role_counts']={k:v['correct'] for k,v in r['conditions'].items()}
s['role_pass']=r['gates']['all_pass']
s['refit']=r['t_star_refit']
assert not s['refit']
s['smoke_checks']=(q/'smoke.log').read_text().count(': OK')
assert s['smoke_checks']==27 and 'closed and verified' in (q/'smoke.log').read_text()
s['ports_closed']={}
for port in [18084,18101,18102,18573,18574,18575,18576]:
    with socket.socket() as sock:
        s['ports_closed'][port]=sock.connect_ex(('127.0.0.1',port))!=0
s['post_gpu']=subprocess.check_output(['nvidia-smi','-i','0,1','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True).splitlines()
s['shutdown_warnings']={str(f):f.read_text(errors='ignore').count('leaked semaphore') for f in [p/'vllm.log',Path('b4_run/e2/object_run/vllm20.log')]}
print(json.dumps(s))
(q/'gates.json').write_text(json.dumps(s,indent=2))
with tarfile.open('gates_final.tgz','w:gz') as t:
    for f in p.glob('*.json'):
        if f.stem not in ('01','03','06'):t.add(f)
    for file in ['qualify.log','qualification/gates.json','qualification/smoke_initial.log','qualification/smoke.log','qualification/object.log','B4E2_packaged_entry.log','b4_run/e2/live.log','b4_run/e2/startup_failure.log']:
        t.add(file)
