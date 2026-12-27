import json,glob,collections
l=json.load(open('../../../../lmfs-champ/v8/status/ecnu_ledger.json',encoding='utf8'))
v=[x for x in l['calls'].values() if x.get('phase')=='w95']
print(collections.Counter(x['state'] for x in v),sum(x['upper'] for x in v if x['state']=='success'))
for p in glob.glob('ecnu-*.jsonl'):
 if 'probe' in p or 'graded' in p:continue
 a=[json.loads(x) for x in open(p,encoding='utf8')]
 print(p,len(a),collections.Counter(x['finish'] for x in a),sum(x['usage']['completion_tokens_details']['reasoning_tokens'] for x in a))
