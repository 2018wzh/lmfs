import json,glob,collections
for p in glob.glob('*.graded.jsonl'):
 a=list(map(json.loads,open(p,encoding='utf8')))
 print(p, [sum((30 if x['kind'] in ('code','cast') else 20) for x in a if x[k]=='correct')/56 for k in ['grade','clean_grade']],collections.Counter(x['kind'] for x in a if x['finish']=='length'))
