from source import *
import threading,datetime,os,time,concurrent.futures as cf,uuid
lock=threading.Lock()
L=Path('../../status/ecnu_ledger.json')
def save(key,m,i,state,cost,**info):
 with lock:
  old=L.read_bytes()
  l=json.loads(old)
  prev=l['calls'].get(key,{}).get('upper',0)
  l['charged_upper']=round(l['charged_upper']+cost-prev,6)
  assert l['charged_upper']<=40000
  l['calls'][key]=dict(phase='w89',model=m,id=i,state=state,upper=cost,at=datetime.datetime.now().isoformat(),**info)
  tmp=L.with_suffix('.w89.tmp')
  tmp.write_text(json.dumps(l,ensure_ascii=False,separators=(',',':')),'utf8')
  assert old==L.read_bytes()
  os.replace(tmp,L)
assert len(q)==392 and sorted(Counter(c['kind'] for c in q.values()).values())==[56]*7
def run(m,n):
 path=Path(m+'.jsonl')
 path.touch()
 done={json.loads(x)['id'] for x in path.read_text('utf8').splitlines()}
 def ask(i):
  if i in done:return True
  c=q[i];p=c['prompt'];img=c['image']
  if img:
   assert img.startswith('data:image/') and ';base64,' in img
   p=[dict(type='text',text=p),dict(type='image_url',image_url=dict(url=img))]
  data=dict(model=m,messages=[dict(role='user',content=p)],max_tokens=4096,thinking={'type':'disabled'})
  for a in range(7):
   key='w89-'+uuid.uuid4().hex
   save(key,m,i,'reserved',50)
   try:
    r=requests.post(base+'/chat/completions',headers=h,json=data,timeout=150,allow_redirects=False)
    s=r.status_code
    if s==200:
     j=r.json();u=j['usage'];x=u['prompt_tokens'];y=u['completion_tokens'];z=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0)
     cost=round((x-.9*z+4*y)*(300 if n==4 else 80)/1e6,6)
     ch=j['choices'][0];ans=(ch['message']['content'] or '').strip()
   except (requests.RequestException,ValueError,KeyError,IndexError,TypeError) as e:
    s=0;print(m,i,type(e).__name__)
   if s==200:
    save(key,m,i,'success',cost,inp=x,out=y,cached=z)
    row=dict(model=m,id=i,kind=c['kind'],answer=ans,finish=ch['finish_reason'],usage=u,key=key)
    with lock:
     with path.open('a',encoding='utf8') as f:print(json.dumps(row,ensure_ascii=False),file=f)
     done.add(i)
     if len(done)<=2 or len(done)%20==0:print(m,len(done),i,c['kind'],len(ans),u if len(done)<=2 else '')
    return True
   save(key,m,i,str(s),0 if s==429 else 50)
   print(m,i,s)
   if s and s<500 and s!=429:
    print(r.text[:200]);return False
   time.sleep(min(60,2**(a+1)))
  return False
 for kind in ['poem','picture']:
  if not ask(next(i for i,c in q.items() if c['kind']==kind)):return
 with cf.ThreadPoolExecutor(n) as pool:list(pool.map(ask,[i for i in q if i not in done]))
 print(m,len(done))
with cf.ThreadPoolExecutor(2) as pool:
 jobs=[pool.submit(run,m,n) for m,n in [('ecnu-max',4),('ecnu-plus',6)]]
 for j in jobs:j.result()
