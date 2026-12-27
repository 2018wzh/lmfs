"""Offline, label-free study of the change from one to two visible tiles."""
from pathlib import Path
import json,base64,urllib.request,subprocess,time,hashlib,math,sys
from datetime import datetime,timezone,timedelta
root=Path(__file__).resolve().parent
assert hashlib.sha256((root/'choice_inputs.json').read_bytes()).hexdigest()=='ceceb3ec878eeec1b3f559d6f039762ec12dc4863a331b3e0a5734927f032dbd'
jobs=json.loads((root/'choice_inputs.json').read_text())
source=Path('/tmp/lmfs-v5-1223-zhw/vision/v5pic')
dest=root/'choice_preds.jsonl'
seen={(x['id'],x['order']) for x in map(json.loads,dest.open()) if not x.get('error')} if dest.exists() else set()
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
    if lp:scores={it['token']:it['logprob'] for it in lp[0]['top_logprobs'] if it['token'] in list('ABCD') and math.isfinite(it['logprob'])}
    return dict(answer=r['message']['content'].strip(),lp=scores)
bad=0
with dest.open('a') as out:
    for i,j in enumerate(jobs):
        path=source/(j['src']+'.png')
        assert path.resolve().parent==source
        img=path.read_bytes()
        assert hashlib.sha256(img).hexdigest()==j['image_sha256']
        for key in ['0123','2301','1302','text']:
            if (j['id'],key) in seen:continue
            order=key if key!='text' else '0123'
            menu=' '.join(f"{chr(65+k)}. {j['options'][int(idx)]}" for k,idx in enumerate(order))
            prompt=j['header']+'\n'+menu+'\n仅输出一个 A-D 字母。\n答案：'
            x=dict(id=j['id'],order=key)
            try:
                x.update(call(prompt,img if key!='text' else b''))
                bad=0
            except Exception as e:
                x['error']=type(e).__name__;bad+=1;time.sleep(2)
            print(json.dumps(x,ensure_ascii=False),file=out,flush=True)
            if bad>=3:raise SystemExit(35)
        if i%10==9:print(i+1,len(jobs),flush=True)
print('complete',flush=True)
