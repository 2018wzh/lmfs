"""Offline, label-free study of the change from one to two visible tiles."""
from pathlib import Path
import json,base64,urllib.request,subprocess,time,hashlib,math,sys
from datetime import datetime,timezone,timedelta
root=Path(__file__).resolve().parent/'compare'
jobs=json.loads((root/'inputs.json').read_text())
dest=root/'teacher.jsonl'
seen={(x['id'],x['shift']) for x in map(json.loads,dest.open()) if not x.get('error')} if dest.exists() else set()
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
    items=([dict(type='image_url',image_url=dict(url=uri))] if image else [])+[dict(type='text',text=prompt)]
    payload=dict(model='qwen4-35b-a3b',temperature=0,logprobs=True,top_logprobs=20,
        messages=[dict(role='user',content=items)],max_tokens=3,chat_template_kwargs=dict(enable_thinking=False))
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    with http.open(req,timeout=55) as f:r=json.load(f)['choices'][0]
    scores={}
    lp=(r.get('logprobs') or {}).get('content') or []
    if lp:scores={it['token']:it['logprob'] for it in lp[0]['top_logprobs'] if it['token'] in list('ABCDEFGHI') and math.isfinite(it['logprob'])}
    return dict(answer=r['message']['content'].strip(),lp=scores)
bad=0
with dest.open('a') as f:
    for ix,r in enumerate(jobs):
        image=(root/r['image']).read_bytes() if r['image'] else b''
        for shift in (0,1):
            if (r['id'],shift) in seen:continue
            a,b=r['candidates'][::1-2*shift]
            prompt='For the following problem select which proposed solution is correct. Ignore the original answer format. Verify all constraints.\n'+r['question']+'\nCandidate A:\n'+a+'\nCandidate B:\n'+b+'\nWhich solution is correct? Reply only A or B.'
            result=dict(id=r['id'],shift=shift)
            try:
                result.update(call(prompt,image))
                bad=0
            except Exception as exc:
                result['error']=type(exc).__name__;bad+=1;time.sleep(2)
            print(json.dumps(result),file=f,flush=True)
            if bad>=4:raise SystemExit('request errors')
        if (ix+1)%16==0:print(ix+1,len(jobs),flush=True)
print('complete')
