from w7report import *
for seed in ['6101','6102']:
 p=Path('w7/mb',seed)
 h=load(p)[0]
 print(seed,mb-h,v-h)
 for d in [a,b,p]:
  for x in map(json.loads,next(d.glob('dev28/*details.jsonl')).open()):
   if x['id'] in (v-h)|{'bank-19-04','bank-43-08'}:
    print(d.name,x['id'],x['kind'],x['final_grade'],str(x['final'])[:35],x['diagnostics'].get('final_source'))
    if d==p and seed=='6101': print(str(x['diagnostics'])[:440],str(x['requests'])[:250])
