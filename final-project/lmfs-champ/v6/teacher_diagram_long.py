"""Controlled paraphrase + independent visual re-solve. Only prequalified geometry train images."""
from pathlib import Path
import json,urllib.request,hashlib,base64,random,time,re,sys
from datetime import datetime, timezone,timedelta
W=Path(__file__).resolve().parent
inbox=W/'diagrams'
jobs=json.loads((inbox/'tasks.json').read_text())
assert len(jobs)==308 and len({x['id'] for x in jobs})==308
out=W/'diagram_long.jsonl'
done={j['id'] for j in map(json.loads,out.open()) if 'error' not in j} if out.exists() else set()
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def answer(q,img,tokens):
    uri='data:image/png;base64,'+base64.b64encode(img).decode()
    items=[dict(type='image_url',image_url=dict(url=uri)),dict(type='text',text=q)]
    payload=dict(model='qwen4-35b-a3b',temperature=.05,messages=[dict(role='user',content=items)],max_tokens=tokens,chat_template_kwargs={'enable_thinking':False})
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    with client.open(req,timeout=80) as f:out=json.load(f)
    v=out['choices'][0]
    return dict(text=v['message']['content'].strip(),reason=v['finish_reason'],n=out['usage']['completion_tokens'])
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
        r['direct']=answer("Only return the exact decimal number. Skip the solution.\n"+p,img,384)
        r['program']=answer("Solve the diagram question using the most concise general algorithm you can. Ignore numeric-only output formatting. Provide only a Python 3 script with result as a number assigned on the last line. No markdown. For tables, transcribe rows as a literal list of integer lists first. Use loops, not hardcoded answers.\n"+p,img,640)
        errors=0
    except Exception as exc:
        r['error']=type(exc).__name__;errors+=1;time.sleep(2)
    r['seconds']=time.monotonic()-start
    with out.open('a') as f:print(json.dumps(r,ensure_ascii=False),file=f)
    if i%10==0:print(i,len(jobs),round(r['seconds'],2),flush=True)
    if errors>=3:raise RuntimeError('teacher unavailable')
print('complete',flush=True)
