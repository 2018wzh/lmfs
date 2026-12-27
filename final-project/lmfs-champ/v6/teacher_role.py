"""Offline, label-free study of the change from one to two visible tiles."""
from pathlib import Path
import json,base64,urllib.request,subprocess,time,hashlib,math,sys
from datetime import datetime,timezone,timedelta
root=Path(__file__).resolve().parent/'aot'
jobs=json.loads((root/'requests.json').read_text())
dest=root/'rollouts.jsonl'
seen={(x['id'],x['tiles'],x['shift']) for x in map(json.loads,dest.open()) if not x.get('error')} if dest.exists() else set()
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def render(path,keep):
    assert path.is_file() and path.resolve().parent==root
    if len(keep)==9:return path.read_bytes()
    shapes=[]
    for t in range(1,10):
        if t in keep:continue
        row,col=divmod(t-1,3)
        x=128*col;y=128*row
        shapes.append(f'rectangle {x},{y} {x+127},{y+127}')
    return subprocess.check_output(['convert',str(path),'-fill','#142236','-draw',' '.join(shapes),'png24:-'],timeout=10)

def call(prompt,image):
    uri='data:image/png;base64,'+base64.b64encode(image).decode()
    items=[dict(type='image_url',image_url=dict(url=uri)),dict(type='text',text=prompt)]
    payload=dict(model='qwen4-35b-a3b',temperature=0,logprobs=True,top_logprobs=20,
        messages=[dict(role='user',content=items)],max_tokens=3,chat_template_kwargs=dict(enable_thinking=False))
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    with http.open(req,timeout=55) as f:r=json.load(f)['choices'][0]
    scores={}
    lp=(r.get('logprobs') or {}).get('content') or []
    if lp:scores={it['token']:it['logprob'] for it in lp[0]['top_logprobs'] if it['token'] in list('ABCDEFGHI') and math.isfinite(it['logprob'])}
    return dict(answer=r['message']['content'].strip(),lp=scores)
bad=0
start=time.monotonic()
with dest.open('a') as f:
    for i,j in enumerate(jobs):
        first=j['first']
        variants=[[],[first],list(range(1,10))]+[[first,k] for k in range(1,10) if k!=first]
        for tiles in variants:
            key=''.join(map(str,tiles))
            img=render(root/j['file'],tiles)
            for shift in (0,1):
                if (j['id'],key,shift) in seen:continue
                if datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':raise SystemExit(20)
                result=dict(id=j['id'],tiles=key,shift=shift)
                try:
                    result.update(call(j['shifted'] if shift else j['prompt'],img))
                    bad=0
                except Exception as exc:
                    result['error']=type(exc).__name__
                    bad+=1;time.sleep(2)
                print(json.dumps(result,ensure_ascii=False),file=f,flush=True)
                if bad>=3:raise SystemExit('teacher unavailable')
        print(i+1,len(jobs),round(time.monotonic()-start,2),flush=True)
