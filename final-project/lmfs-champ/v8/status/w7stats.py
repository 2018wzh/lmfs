from pathlib import Path
import json,collections
S=Path('../v6_review_1224/sprint7')
def read(p):
 d=p/'dev28'
 rows=[json.loads(s) for s in next(d.glob('*details.jsonl')).open()]
 assert len(rows)==448
 return {r['id']:r['kind'] for r in rows if r['final_grade']=='correct'}
a,b=[S/('z7ymbpick_'+k) for k in 'ab']
mb=read(S/'mb_tuning').keys()&read(S/'mb_tuning2').keys()
v=read(a).keys()&read(b).keys()
print(len(mb),len(v))
for p in [a,b,Path('cross_slot/6101'),Path('cross_slot/6102'),*sorted(Path('w7').glob('*/*'))]:
 if not list(p.glob('dev28/*summary.json')):continue
 h=read(p)
 m=json.loads(next(p.glob('dev28/*summary.json')).read_text())
 r=json.loads(next(p.glob('dev28/*run.json')).read_text())
 print(str(p).split('/')[-2:],round(m['final_points'],5),dict(collections.Counter(h.values())),len(mb&h.keys()),len(v&h.keys()),round(m['final_p95_ms']),r['peak_observed_gpu_mib'],m['error_tag_counts'],m['http_400_count'])
