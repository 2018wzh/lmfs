"""Controlled paraphrase + independent visual re-solve. Only prequalified geometry train images."""
from pathlib import Path
import json,urllib.request,hashlib,base64,random,time,re,sys
from datetime import datetime, timezone,timedelta
W=Path(__file__).resolve().parent
inbox=W/'diagrams'
jobs=json.loads((inbox/'tasks.json').read_text())
assert len(jobs)==308 and len({x['id'] for x in jobs})==308
out=W/'diagram_q4.jsonl'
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
    p=j['prompt']
    path=(inbox/j['image']).resolve()
    assert path.is_relative_to(inbox.resolve()) and path.is_file()
    img=path.read_bytes()
    r=dict(id=j['id'],image_sha256=hashlib.sha256(img).hexdigest())
    start=time.monotonic()
    try:
        r['direct']=call(p,img,45,0)
        r['script']=call('Solve the math problem by reading the image. Use Python with named variables or literal rows of the visible grid so a different person can check what you read. Use a general method to compute the result. Return only the code. Last assignment result = expression, no Markdown. Ignore answer formatting in the problem.\n'+p,img,260,.1)
        r['facts']=call('Read the diagram. If it is a grid of numbers, return only a rectangular Python list of integer rows. For a blue and white grid encode blue=1, white=0. For angles return a list of the angle measures in degrees from left to right (x=-1). No explanation.',img,210,0)
        errors=0
    except Exception as exc:
        r['error']=type(exc).__name__;errors+=1;time.sleep(2)
    r['seconds']=time.monotonic()-start
    with out.open('a') as f:print(json.dumps(r,ensure_ascii=False),file=f)
    if i%10==0:print(i,len(jobs),round(r['seconds'],2),flush=True)
    if errors>=3:raise RuntimeError('teacher unavailable')
print('complete',flush=True)
