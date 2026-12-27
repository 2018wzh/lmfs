"""Train-only sequential Qwen4 vision audit. Never transmit gold labels."""
import base64,json,math,time,urllib.request,re
from pathlib import Path
rows=[json.loads(x) for x in Path('train.jsonl').read_text().splitlines()]
out=Path('teacher.jsonl')
done={json.loads(s)['id'] for s in out.read_text().splitlines() if 'error' not in json.loads(s)} if out.exists() else set()
def call(prompt,image=None,n=256):
    content=[{'type':'text','text':prompt}]
    if image:
        b=base64.b64encode(Path(image).read_bytes()).decode()
        content.insert(0,{'type':'image_url','image_url':{'url':'data:image/png;base64,'+b}})
    body=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=content)],temperature=0.15,max_tokens=n,stop=['\n'],chat_template_kwargs=dict(enable_thinking=False))
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as resp:
        ch=json.load(resp)['choices'][0]
    if ch['finish_reason']!='stop':raise ValueError('truncated')
    return ch['message']['content'].strip()
def agree(a,b):
    try:return math.isclose(float(a),float(b),abs_tol=1e-6,rel_tol=1e-6)
    except ValueError:return a==b
pic=[r for r in rows if r['prefix']=='[PICTURE]']
maths=[r for r in rows if r['prefix']=='[MATH]']
jobs=pic[:32]+maths[:32]+pic[32:]+maths[32:]
fails=0
for i,r in enumerate(jobs):
    if r['id'] in done:continue
    rec=dict(id=r['id'],kind=r['kind'])
    try:
        p=r['prompt'].split('\n',1)[1]
        pred=call(p,r['image'])
        rec.update(pred=pred,correct=agree(pred,r['target']))
        if r['kind']=='math':
            en=call('Translate this problem into English in one line, retaining all numbers and variable names. Do not solve it.\n'+p,n=384)
            ans=call(en+'\nOutput only the final numeric answer.',r['image'])
            rec.update(en=en,en_pred=ans,en_correct=agree(ans,r['target']))
        else:
            blank=call(p)
            rec.update(no_image=blank,text_correct=agree(blank,r['target']))
        fails=0
    except ValueError as e:
        rec['error']=str(e)
    except Exception as e:
        rec['error']=type(e).__name__+': '+str(e)[:150]
        fails+=1
        time.sleep(2)
    with out.open('a') as f:print(json.dumps(rec,ensure_ascii=False),file=f)
    if (i+1)%16==0:print(i+1,len(jobs),flush=True)
    if fails>=4:raise SystemExit('teacher unavailable')
print('finished',len(jobs))
