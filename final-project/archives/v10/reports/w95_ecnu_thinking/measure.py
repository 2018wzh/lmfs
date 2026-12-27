from source import *
import threading,datetime,os,time,concurrent.futures as cf,uuid
lock=threading.Lock()
L=Path('../../../../lmfs-champ/v8/status/ecnu_ledger.json')
assert len(q)==392 and sorted(Counter(c['kind'] for c in q.values()).values())==[56]*7
def save(key,model,i,state,cost,**kw):
 with lock:
  old=L.read_bytes();l=json.loads(old);calls=l['calls']
  delta=cost-calls.get(key,{}).get('upper',0)
  assert sum(v['upper'] for v in calls.values() if v.get('phase')=='w95')+delta<1500
  l['charged_upper']=round(l['charged_upper']+delta,6)
  calls[key]=dict(phase='w95',model=model,id=i,state=state,upper=cost,at=datetime.datetime.now().isoformat(),**kw)
  tmp=L.with_suffix('.w95.tmp');tmp.write_text(json.dumps(l,ensure_ascii=False,separators=(',',':')),'utf8')
  assert old==L.read_bytes()
  os.replace(tmp,L)
def ask(model,i,tag,params):
 c=q[i];p=c['prompt'];img=c['image']
 if img:
  assert img.startswith('data:image/') and ';base64,' in img
  p=[dict(type='text',text=p),dict(type='image_url',image_url=dict(url=img))]
 data=dict(model=model,messages=[dict(role='user',content=p)],**params)
 for a in range(7):
  key='w95-'+uuid.uuid4().hex
  save(key,model,i,'reserved',15,tag=tag)
  t=time.monotonic()
  try:
   r=requests.post(base+'/chat/completions',headers=h,json=data,timeout=240,allow_redirects=False)
   s=r.status_code
   if s==200:
    j=r.json();u=j['usage'];x=u['prompt_tokens'];y=u['completion_tokens'];z=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
    cost=round((x-.9*z+4*y)*(300 if model=='ecnu-max' else 80)/1e6,6)
    ch=j['choices'][0];msg=ch['message'];ans=(msg['content'] or '').strip()
  except (requests.RequestException,ValueError,KeyError,IndexError,TypeError) as e:
   s=0;print(model,i,type(e).__name__)
  if s==200:
   row=dict(model=model,id=i,kind=c['kind'],answer=ans,finish=ch['finish_reason'],usage=u,key=key,seconds=time.monotonic()-t,params=params,reason_chars=len(msg.get('reasoning_content') or ''),served=j.get('model'))
   save(key,model,i,'success',cost,inp=x,out=y,cached=z,tag=tag)
   with lock:
    with open(model+'-'+tag+'.jsonl','a',encoding='utf8') as f:print(json.dumps(row,ensure_ascii=False),file=f)
    print(model,i,tag,row['finish'],len(ans),row['reason_chars'],u if tag.startswith('probe') else y)
   return
  save(key,model,i,str(s),0 if 400<=s<500 else 15,tag=tag)
  print(model,i,s)
  if s and s<500 and s!=429:return
  time.sleep(min(60,2**(a+1)))
models={'ecnu-max':4,'ecnu-plus':6}
if __name__=='__main__':
 ids=[i for i,c in q.items() if c['kind']=='math'][:2]
 def probe(model):
  with cf.ThreadPoolExecutor(models[model]) as pool:
   jobs=[pool.submit(ask,model,i,'probe'+k,dict(enable_thinking=True,max_tokens=4096,**v)) for i in ids for k,v in [('on',{}),('low',dict(reasoning_effort='low')),('high',dict(reasoning_effort='high')),('budget',dict(thinking_budget=256))]]
   for j in jobs:j.result()
 with cf.ThreadPoolExecutor(2) as pool:list(pool.map(probe,models))
