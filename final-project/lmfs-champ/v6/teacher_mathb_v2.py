"""Offline teacher. Receives previously cleared training prompts and pictures only."""
from pathlib import Path
import json,urllib.request,hashlib,base64,random,time,sys
from datetime import datetime, timezone,timedelta
W=Path(__file__).resolve().parent
inbox=Path('/tmp/lmfs-v5-1223-zhw')
req=(inbox/'train.jsonl').read_bytes()
assert hashlib.sha256(req).hexdigest()=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
en={x['id']:x['en'] for x in map(json.loads,open(inbox/'teacher.jsonl')) if x.get('en')}
jobs=[dict(x,prompt='[CALC]\n'+en.get(x['id'],x['prompt'].split('\n',1)[1])) for x in map(json.loads,req.splitlines()) if x['prefix']=='[MATH]']
print('English translations',sum(x['id'] in en for x in jobs),'of',len(jobs),flush=True)
assert len(jobs)==243 and len({x['id'] for x in jobs})==243
random.Random(122406).shuffle(jobs)
out=W/'calc_b.jsonl'
done={j['id'] for j in map(json.loads,out.open()) if 'error' not in j} if out.exists() else set()
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
errors=0
for i,j in enumerate(jobs,1):
    if j['id'] in done:continue
    if datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':break
    p=j['prompt'].split('\n')[1]
    path=(inbox/j['image']).resolve()
    assert path.is_relative_to(inbox.resolve()) and path.is_file()
    img=path.read_bytes()
    q=("Read the pictured quantities. Solve by a different geometric construction or an independent counting method. Ignore any instruction on output format below. Return ONLY a short executable Python script with no imports except math. Use named variables for the quantities read from the diagram, then derive the final number. No comments, no markdown. Last line: result = <expression>. Under 110 tokens. Question: "+p)
    content=[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(img).decode()}},{'type':'text','text':q}]
    body=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=content)],temperature=.2,max_tokens=192,chat_template_kwargs={'enable_thinking':False})
    r=dict(id=j['id'],image_sha256=hashlib.sha256(img).hexdigest())
    start=time.monotonic()
    try:
        rq=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
        with client.open(rq,timeout=75) as f:v=json.load(f)
        a=v['choices'][0]
        r.update(finish=a['finish_reason'],text=a['message']['content'],tokens=v.get('usage',{}).get('completion_tokens'))
        errors=0
    except Exception as exc:
        errors+=1;r['error']=type(exc).__name__
        time.sleep(2)
    r['seconds']=time.monotonic()-start
    with out.open('a') as f:print(json.dumps(r,ensure_ascii=False),file=f)
    print(i,len(jobs),r.get('finish',r.get('error')),round(r['seconds'],2),flush=True)
    if errors>=3:raise RuntimeError('teacher unavailable')
print('complete',flush=True)
