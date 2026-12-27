"""Controlled paraphrase + independent visual re-solve. Only prequalified geometry train images."""
from pathlib import Path
import json,urllib.request,hashlib,base64,random,time,re,sys
from datetime import datetime, timezone,timedelta
W=Path(__file__).resolve().parent
inbox=Path('/tmp/lmfs-v5-1223-zhw/vision')
req=(inbox/'requests.json').read_bytes()
assert hashlib.sha256(req).hexdigest()=='8080f587fbdbf1c0472a4fb1782a7169dc67dbd416e1f223b257cc3c3163f1be'
jobs=[x for x in json.loads(req) if x['kind']=='picture']
assert len(jobs)==181 and len({x['id'] for x in jobs})==181
random.Random(122408).shuffle(jobs)
out=W/'picture_reason.jsonl'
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
    p=j['prompt'].replace('[PICTURE]','').strip()
    path=(inbox/j['image']).resolve()
    assert path.is_relative_to(inbox.resolve()) and path.is_file()
    img=path.read_bytes()
    r=dict(id=j['id'],image_sha256=hashlib.sha256(img).hexdigest())
    start=time.monotonic()
    try:
        r['clues']=call('仔细读取这张图谜里的实际文字、数量、位置、动作和方向。找出最关键的两处线索，只描述能看见的客观事实。不要猜成语或答案，用不超过45个汉字回答。',img,112,.15)
        if r['clues']:
            r['guess']=call('根据可见线索回答图谜，仅输出最可能的一个中文短答案，禁止解释。题面：'+p+'\n可见线索：'+r['clues'],None,32,0)
        r['guess2']=call('比较图中元素的相对关系、中文字形、数量及谐音。遵从原题答案类型，只回答最可能的一个中文谜底。\n'+p,img,40,0)
        r['recheck']=call('图谜的原题：'+p+'\n请核对该线索描述是否逐项都有图像支持，若方向、数量、物体或文字有一处不符请选B。仅输出A或B。A完全符合 B不符合。\n描述：'+r['clues'],img,5,0)
        errors=0
    except Exception as exc:
        errors+=1;r['error']=type(exc).__name__
        time.sleep(2)
    r['seconds']=time.monotonic()-start
    with out.open('a') as f:print(json.dumps(r,ensure_ascii=False),file=f)
    if i%8==0:print(i,len(jobs),round(r['seconds'],2),flush=True)
    if errors>=3:raise RuntimeError('teacher unavailable')
print('complete',flush=True)
