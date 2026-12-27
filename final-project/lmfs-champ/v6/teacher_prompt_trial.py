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
random.Random(122409).shuffle(jobs)
out=W/'gepa_m1.jsonl'
done={j['id'] for j in map(json.loads,out.open()) if 'error' not in j} if out.exists() else set()
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def call(text,im=None,n=192,temp=.2):
    items=[{'type':'text','text':text}]
    if im: items.insert(0,{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(im).decode()}})
    body=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=items)],temperature=temp,max_tokens=n,chat_template_kwargs={'enable_thinking':False})
    rq=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with client.open(rq,timeout=90) as f:a=json.load(f)['choices'][0]
    return a['message']['content'].strip() if a['finish_reason']=='stop' else ''
# Two short alternative instructions. Historical feedback has no test or Dev content.
reflections=W/'prompts_m1.json'
if not reflections.exists():
    hist=list(map(json.loads,(W/'calc_a.jsonl').open()))
    examples=[{'question':next(j['prompt'].split('\n')[1] for j in jobs if j['id']==x['id']),'response':x['text'][:250]} for x in hist[:6]]
    tweaks=[]
    for req in ['geometric construction and unit consistency','coordinate or direct arithmetic cross checks']:
        goal='An offline train-only pilot of short visual Python math scripts had 261 verified out of 307. Problems included 35 wrong numeric results and 9 constant-only scripts. Based on the problem distribution below, write ONE reusable instruction for the student to solve by '+req+'. Return only one English sentence, fewer than 32 words. No answer, no constants specific to a question, no code. It must ask for a Python script.\n'+json.dumps(examples,ensure_ascii=False)
        tweaks.append(call(goal,None,124,.4))
    reflections.write_text(json.dumps(tweaks,ensure_ascii=False))
tweaks=json.loads(reflections.read_text())
if len(tweaks)!=2 or not all(isinstance(t,str) and 15<len(t)<=330 and '\n' not in t and '`' not in t for t in tweaks):raise ValueError('review proposal format')
print(tweaks,flush=True)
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
        for idx,priority in enumerate(tweaks):
            q=priority+'\n'+p+'\nIgnore the question’s output-format request. Return only a concise Python script (<130 tokens). Do not just print a literal. Last line: result = expression. No markdown or comments.'
            r['code'+str(idx)]=call(q,img,192,0)
        errors=0
    except Exception as exc:
        errors+=1;r['error']=type(exc).__name__
        time.sleep(2)
    r['seconds']=time.monotonic()-start
    with out.open('a') as f:print(json.dumps(r,ensure_ascii=False),file=f)
    if i%8==0:print(i,len(jobs),round(r['seconds'],2),flush=True)
    if errors>=3:raise RuntimeError('teacher unavailable')
print('complete',flush=True)
