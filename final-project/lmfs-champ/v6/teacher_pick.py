"""Offline, label-free study of the change from one to two visible tiles."""
from pathlib import Path
import json,base64,urllib.request,subprocess,time,hashlib,math,sys
from datetime import datetime,timezone,timedelta
root=Path(__file__).resolve().parent/'aot'
jobs=json.loads((root/'requests.json').read_text())
dest=root/'pick_trial.jsonl'
seen={(x['id'],x['tiles'],x['view']) for x in map(json.loads,dest.open()) if not x.get('error')} if dest.exists() else set()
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
with dest.open('a') as f:
    bad=0
    for i,j in enumerate(jobs):
        for first in [j['first'],1+((j['first']-1+4)%9)]:
            img=render(root/j['file'],[first])
            for view in ['direct','why']:
                if (j['id'],str(first),view) in seen:continue
                if datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':raise SystemExit(20)
                lead='这是一张按从左到右从上到下编号1至9的九宫格动漫角色图片，深蓝色都是不可见区域。只有第'+str(first)+'格可见。为了识别角色，要选择下一格。'
                tail='仅返回一个最有可能看到脸或辨认性服饰的未揭开格号。' if view=='direct' else '根据已知局部的位置推测人物姿势，优先选择最能看到面部或头发的位置。只回答一位数字，不要解释。'
                q=lead+'可选格：'+'、'.join(str(x) for x in range(1,10) if x!=first)+'。'+tail
                r=dict(id=j['id'],tiles=str(first),view=view)
                try:
                    r['proposal']=call(q,img)['answer']
                    bad=0
                except Exception as exc:
                    r['error']=type(exc).__name__;bad+=1;time.sleep(2)
                print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
                if bad>=3:raise SystemExit('teacher unavailable')
        if i%10==0:print(i+1,len(jobs),flush=True)
print('complete',flush=True)
