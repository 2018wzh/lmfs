"""Trainer-side hold-one-proposal-out check with counterbalanced choices. No answers sent."""
import pathlib,hashlib,json,urllib.request,base64,concurrent.futures,time,datetime
B=pathlib.Path('/tmp/lmfs-v5-1223-zhw')
W=pathlib.Path(__file__).resolve().parent
rows=lambda f:list(map(json.loads,f.open()))
pic=(B/'vision/requests.json').read_bytes()
assert hashlib.sha256(pic).hexdigest()=='8080f587fbdbf1c0472a4fb1782a7169dc67dbd416e1f223b257cc3c3163f1be'
src=B/'train.jsonl'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
images={j['id']:j for j in json.loads(pic) if j['kind']=='picture'}
text={j['id']:j for j in rows(src) if j['prefix']=='[RIDDLE]'}
assert len(images)==181 and len(text)==426
def ask(prompt,img=None):
    items=[{'type':'text','text':prompt}]
    if img is not None:items.insert(0,{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(img).decode()}})
    body=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=items)],temperature=0,max_tokens=6,chat_template_kwargs=dict(enable_thinking=False))
    u=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(u,timeout=60) as f:res=json.load(f)['choices'][0]
    s=res['message']['content'].strip()
    return s if s in ['A','B','C'] else '?'
def trial(pair):
    typ,r,a,b=pair
    img=None
    if typ=='picture':
        d=images[r['id']]
        p=(B/'vision'/d['image']).resolve()
        assert p.is_relative_to((B/'vision').resolve())
        img=p.read_bytes()
        assert hashlib.sha256(img).hexdigest()==r['image_sha256']
        q=d['prompt'].replace('[PICTURE]','').strip()
    else:q=text[r['id']]['prompt'].replace('[RIDDLE]','').strip()
    record=dict(kind=typ,id=r['id'])
    try:
        record['responses']=[ask('根据图片可见的内容（若有）和谜面逐项核对。哪个候选同时满足语义、字形与谐音要求？若两个都不成立或无法确定选 C。只答 A、B 或 C。\n'+q+'\nA '+x+'\nB '+y+'\nC 无法选择\n答案：',img) for x,y in ((a,b),(b,a))]
    except Exception as e:record['error']=type(e).__name__
    return record
dest=W/'sprint_duel.jsonl'
with dest.open('x') as out:
    for typ,fn,k1,k2,n in [('picture','picture_reason.jsonl','guess2','guess',1),('riddle','riddle_twin.jsonl','direct','third',4)]:
        items=[(typ,r,r[k1],r[k2]) for r in rows(W/fn) if all(0<len(r.get(k,''))<=35 for k in (k1,k2)) and r[k1]!=r[k2]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            for i in range(0,len(items),10):
                if datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':raise SystemExit(2)
                probed=list(ex.map(trial,items[i:i+10]))
                for r in probed:print(json.dumps(r),file=out,flush=True)
                errors=sum(bool(r.get('error')) for r in probed)
                print(typ,min(i+10,len(items)),len(items),errors,flush=True)
                if errors>1:raise RuntimeError('stop')
print('complete',flush=True)
