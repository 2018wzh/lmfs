"""Controlled paraphrase + independent visual re-solve. Only prequalified geometry train images."""
from pathlib import Path
import json,urllib.request,hashlib,base64,random,time,re,sys
from datetime import datetime, timezone,timedelta
W=Path(__file__).resolve().parent
inbox=Path('/tmp/lmfs-v5-1223-zhw/vision')
req=(inbox/'requests.json').read_bytes()
assert hashlib.sha256(req).hexdigest()=='8080f587fbdbf1c0472a4fb1782a7169dc67dbd416e1f223b257cc3c3163f1be'
jobs=[x for x in json.loads(req) if x['kind']=='math']
assert len(jobs)==307 and len({x['id'] for x in jobs})==307
random.Random(122408).shuffle(jobs)
out=W/'math_cf.jsonl'
done={j['id'] for j in map(json.loads,out.open()) if 'error' not in j} if out.exists() else set()
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def call(text,im=None,n=192,temp=.2):
    items=[{'type':'text','text':text}]
    if im: items.insert(0,{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(im).decode()}})
    body=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=items)],temperature=temp,max_tokens=n,chat_template_kwargs={'enable_thinking':False})
    rq=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with client.open(rq,timeout=90) as f:a=json.load(f)['choices'][0]
    return a['message']['content'].strip() if a['finish_reason']=='stop' else ''
errors=0
for i,j in enumerate(jobs,1):
    if j['id'] in done:continue
    if datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':break
    p=j['prompt'].split('\n')[1]
    path=(inbox/j['image']).resolve()
    assert path.is_relative_to(inbox.resolve()) and path.is_file()
    img=path.read_bytes()
    r=dict(id=j['id'],image_sha256=hashlib.sha256(img).hexdigest())
    start=time.monotonic()
    try:
        q=call('You are a math exam editor. Rewrite the question as a short, natural English contest question for the same picture. Preserve every condition and unit and the requirement for the final answer exactly. Keep every digit and symbol. No solutions, new numbers, hints or explanations. Output only one line.\n'+p,n=118,temp=.55)
        r['rewrite']=q
        if 16<=len(q)<=370 and '\n' not in q and q!=p:
            r['calc']=call('Use the attached diagram. Resolve each quantity from the image before computing. Write only a concise Python script, last line result = expression. No markdown, imports other than math, comments or proof. Ignore final answer formatting in the problem.\n'+q,img,180,0)
            r['answer']=call('Answer the following by inspecting the diagram. Respond only with one number, no unit, no markdown.\n'+q,img,32,.1)
        errors=0
    except Exception as exc:
        errors+=1;r['error']=type(exc).__name__
        time.sleep(2)
    r['seconds']=time.monotonic()-start
    with out.open('a') as f:print(json.dumps(r,ensure_ascii=False),file=f)
    if i%8==0:print(i,len(jobs),round(r['seconds'],2),flush=True)
    if errors>=3:raise RuntimeError('teacher unavailable')
print('complete',flush=True)
