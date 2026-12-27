from pathlib import Path
import json,collections,hashlib
s=Path('../v6_review_1224/sprint7')
def load(d):
 d=d/'dev28'
 m=json.loads(next(d.glob('*summary.json')).read_text())
 r=json.loads(next(d.glob('*run.json')).read_text())
 assert m['total']==448 and not m['calib_requests'] and not m['locked_holdout_requests'] and m['snapshot']=='local_bank_sha256'
 rows=[json.loads(x) for x in next(d.glob('*details.jsonl')).open()]
 z=sorted([x for x in rows if x['kind']!='object'],key=lambda x:x['id'])
 assert hashlib.sha256(chr(10).join(t['id']+t['kind'] for t in z).encode()).hexdigest()=='ceaa4cc85bc2d60a3ec656d849a4abb4ba5e0d01bb53d8504c2e6615e95b6926'
 good=[x for x in rows if x['final_grade']=='correct']
 return {x['id'] for x in good if x['kind']!='object'},collections.Counter(x['kind'] for x in good),m,r
a,b=[s/('z7ymbpick_'+k) for k in 'ab']
mb=load(s/'mb_tuning')[0]&load(s/'mb_tuning2')[0]
v=load(a)[0]&load(b)[0]
assert (len(mb),len(v))==(244,251)
for p in [a,b,Path('cross_slot/6101'),Path('cross_slot/6102'),*sorted(Path('w7').glob('*/*'))]:
 if not list(p.glob('dev28/*summary.json')):continue
 h,c,m,r=load(p)
 print('/'.join(p.parts[-2:]),round(m['final_points'],6),*[c[k] for k in 'arc picture poem riddle math code cast object'.split()],len(mb&h),len(v&h),round(m['final_p95_ms']),r['peak_observed_gpu_mib'],m['http_400_count'],{k:n for k,n in m['error_tag_counts'].items() if k in ['EMPTY_OUTPUT','BACKEND_ERROR','TIMEOUT']})
