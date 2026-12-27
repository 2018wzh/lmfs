"""Sequential local Qwen4 audit, blind to labels. Only retain complete candidate distributions."""
from pathlib import Path
import urllib.request,json,time,random,base64,re,math
jobs=json.loads(Path('requests.json').read_text())
out=Path('answers.jsonl')
done={r['id'] for r in map(json.loads,out.open()) if 'error' not in r} if out.exists() else set()
def call(prompt,kind,image=None):
    content=[{'type':'text','text':prompt}]
    if image:
        uri='data:image/png;base64,'+base64.b64encode(Path(image).read_bytes()).decode()
        content.insert(0,dict(type='image_url',image_url={'url':uri}))
    req=dict(model='qwen4-35b-a3b',temperature=0,max_tokens={'math':512,'cast':2,'picture':48}[kind],
             chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role='user',content=content)])
    if kind=='cast':req.update(logprobs=True,top_logprobs=20)
    query=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(req).encode(),{'Content-Type':'application/json'})
    result=json.load(urllib.request.urlopen(query,timeout=90))['choices'][0]
    item={'text':result['message']['content'],'finish':result['finish_reason']}
    if kind=='cast':
        labels='ABCDEFGHI'
        lp=(result.get('logprobs') or {}).get('content') or []
        m={v['token']:v['logprob'] for v in lp[0]['top_logprobs'] if v['token'] in list(labels)} if lp else {}
        if set(m)==set(labels) and all(math.isfinite(v) for v in m.values()):
            item['logp']=[m[l] for l in labels]
    return item
bad=0
for i,r in enumerate(jobs):
    if r['id'] in done:continue
    rec=dict(id=r['id'],kind=r['kind'])
    t=time.monotonic()
    try:
        k,p,im=r['kind'],r['prompt'],r['image']
        rec['pred']=call(p,k,im)
        if k=='cast':
            names=re.findall(r'^([A-I]) (.+)$',p,flags=re.M)
            assert len(names)==9
            q=re.sub(r'^([A-I]) (.+)$',lambda z:z[1]+' '+names[(ord(z[1])-65+3)%9][1],p,flags=re.M)
            rec['shift3']=call(q,k,im)
        elif k=='picture':
            rec['text_only']=call(p,k)
            alt=next(a for a in jobs[i+1:]+jobs[:i] if a['kind']==k and a['prompt']==p)
            rec['swapped']=call(p,k,alt['image'])
            rec['swapped_id']=alt['id']
        bad=0
    except Exception as e:
        rec['error']=type(e).__name__+' '+str(e)[:100]
        bad+=1
        time.sleep(2)
    rec['seconds']=time.monotonic()-t
    with out.open('a') as f:print(json.dumps(rec,ensure_ascii=False),file=f)
    if (i+1)%16==0:print(i+1,len(jobs),flush=True)
    if bad>=4:raise RuntimeError('teacher did not recover')
print('done',len(jobs))
