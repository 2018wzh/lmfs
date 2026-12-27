from pathlib import Path as P
import json,hashlib,requests,time,concurrent.futures,collections,os,sys
sys.path.insert(0,'w94')
from w94run import monitor,threading,stop,peak,own
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
m=P('runtime_v10/contracts/split_manifest.json').read_bytes()
assert hashlib.sha256(m).hexdigest()=='166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
m=json.loads(m);s=m['splits'];q={}
assert len(set(s['dev']))==28 and set(s['dev']).isdisjoint(s['calib']+s['locked_holdout'])
for b in s['dev']:
 raw=P(f'w82/banks/{b}/cards.json').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==m['bank_sha256'][b]
 for j,c in enumerate(json.loads(raw),1):
  if c['kind']!='object':q[f'bank-{b}-{j:02}']=c
assert len(q)==392 and sorted(collections.Counter(c['kind'] for c in q.values()).values())==[56]*7
url='http://127.0.0.1:28635/v1/'
def client():
 x=requests.Session();x.trust_env=False;return x
def ask(i):
 c=q[i];k=c['kind'];p=c['prompt']
 if c['image']:p=[dict(type='text',text=p),dict(type='image_url',image_url=dict(url=c['image']))]
 model={'cast':'cast-v8','picture':'pic3','riddle':'pic3'}.get(k,base)
 with client() as x:
  t=time.monotonic()
  r=x.post(url+'chat/completions',json=dict(model=model,messages=[dict(role='user',content=p)],temperature=0,max_tokens=1024,seed=6101),timeout=120,allow_redirects=False)
  r.raise_for_status();ch=r.json()['choices'][0]
  return dict(id=i,kind=k,model=model,answer=(ch['message']['content'] or '').strip(),seconds=time.monotonic()-t,finish=ch['finish_reason'])
for _ in range(240):
 try:
  models={P(x['id']).name:x['id'] for x in client().get(url+'models',timeout=2,allow_redirects=False).json()['data']}
  break
 except Exception:time.sleep(1)
print(models);assert set(models)=={'base_mb','pic3','cast-v8'} and own()>0
base=models['base_mb']
with open('w97/direct.jsonl','x') as f,concurrent.futures.ThreadPoolExecutor(4) as ex:
 for job in concurrent.futures.as_completed([ex.submit(ask,i) for i in q]):print(json.dumps(job.result()),file=f,flush=True)
print('done')
