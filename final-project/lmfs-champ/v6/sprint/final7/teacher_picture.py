"""Use only canonical training inputs without targets, compared by a separate process."""
from teacher_grid import D,Z,digest,api,healthy,now
from datetime import datetime
from zipfile import ZipFile
import base64,time,urllib.request,fcntl,json,os
def query(item,b,mode):
    p=item['prompt']
    if mode=='evidence':
        p=p.split('。')[0]+'。仅用 JSON 输出三个字段 visible（图中能直接看到的汉字、图案与数量），relation（相对位置或字形关系），answer（符合题目要求的简短答案）。请勿输出解释、Markdown 或多余文本。'
    msg=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(b).decode())),dict(type='text',text=p)]
    budget=320 if mode=='compute'else 0
    limit=(144 if mode=='evidence'else 48)+budget
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=msg)],temperature=0.,seed=7551,max_tokens=limit,
            reasoning={'exclude':True},thinking_budget=budget,chat_template_kwargs=dict(enable_thinking=budget>0))
    request=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    r=dict(id=item['id'],sha=digest(b),arm=mode,limit=limit,budget=budget,prompt_sha=digest(p.encode()))
    start=time.monotonic()
    try:
        with api.open(request,timeout=110)as f:ret=json.load(f)
        c=ret['choices'][0];u=ret['usage']
        r.update(answer=(c['message'].get('content')or '').strip(),tokens=u['completion_tokens'],finish=c['finish_reason'],
                 reported_thinking=(u.get('completion_tokens_details')or {}).get('reasoning_tokens'))
    except Exception as e:r['error']=type(e).__name__
    r['wall_ms']=round(1000*(time.monotonic()-start),1)
    return r
def main():
    assert __debug__ and str(D)=='/tmp/lmfs-v6-zhw-1224/final7'
    os.umask(0o077)
    lock=(D.parent/'teacher.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    healthy()
    p=D/'picture_train.zip'
    assert digest(p.read_bytes())=='ece56d0f731e098f5f0ad6935ff44fa07317896cf349db6969fbe94b725f52e1'
    z=ZipFile(p)
    items=json.loads(z.read('inputs.json'))
    assert z.testzip()is None and len(z.namelist())==285 and len(items)==len({t['id']for t in items})==284
    for t in items:
        assert set(t)=={'image','id','prompt'} and t['image']=='images/'+t['id']+'.png' and digest(z.read(t['image']))[:24]==t['id']
    out=D/'picture_teacher.jsonl'
    errors=0
    modes=['direct','compute','evidence']
    with out.open('x')as f:
        for i,t in enumerate(items):
            k=i%3
            for mode in modes[k:]+modes[:k]:
                if now()>=datetime(2026,12,25,11,30,tzinfo=Z)or(D/'stop').exists():raise SystemExit(4)
                rec=query(t,z.read(t['image']),mode)
                print(json.dumps(rec,ensure_ascii=False),file=f,flush=True)
                errors=errors+1 if 'error'in rec else 0
                if errors>=3:raise RuntimeError('teacher unavailable')
            if i%10==9:print(now(),'done',i+1,flush=True)
    healthy();print(now(),digest(out.read_bytes()),flush=True)
if __name__=='__main__':main()
