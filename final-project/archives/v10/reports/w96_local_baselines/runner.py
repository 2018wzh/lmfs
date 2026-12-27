import gzip,json,urllib.request as u,sys,concurrent.futures as cf,time,pathlib,urllib.error
base=sys.argv[1]=='base'
url='http://127.0.0.1:'+('18092' if base else '18080')+'/v1/'
for _ in range(360):
 try:
  model=json.load(u.urlopen(url+'models',timeout=5))['data'][0]['id']
  break
 except Exception:time.sleep(2)
assert model==('w96' if base else 'qwen4-35b-a3b')
def ask(x):
 i,p,img=x
 if tier=='cot':p+='\n请先逐步推理，最后按原题要求给出答案。'
 if img:p=[dict(type='text',text=p),dict(type='image_url',image_url=dict(url=img))]
 body=dict(model=model,messages=[dict(role='user',content=p)],max_tokens=4096,temperature=0,chat_template_kwargs=dict(enable_thinking=False))
 for a in range(3):
  try:
   r=json.load(u.urlopen(u.Request(url+'chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=600))
   c=r['choices'][0];m=c['message']
   assert not m.get('reasoning_content') and not m.get('reasoning') and not (r['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens'),str(r['usage'])
   with open(f,'a') as out:print(json.dumps(dict(id=i,content=m['content'] or '',usage=r['usage'],finish=c['finish_reason'])),file=out)
   return
  except urllib.error.HTTPError as e:
   print(i,e.code,e.read()[:300],flush=True)
   if e.code==400 or a==2:raise
   time.sleep(5)
for tier in (['direct','cot'] if base else ['off']):
 f=pathlib.Path(tier+'.jsonl')
 done={json.loads(l)['id'] for l in f.read_text().splitlines()} if f.exists() else set()
 jobs=[x for x in json.load(gzip.open('dev.gz')) if x[0] not in done]
 if jobs:ask(jobs.pop(0))
 with cf.ThreadPoolExecutor(16 if base else 2) as ex:list(ex.map(ask,jobs))
 print(tier,'done')
