"""Fresh diagnostic-only set. Draw all verification slots even when they would be skipped."""
from teacher_grid import D,Z,healthy,now,api,digest
from datetime import datetime
import os,json,fcntl,urllib.request,base64,time,random,zipfile
def ask(t,b,idx):
    p=t['prompt'].removesuffix(' Return the number only.')
    instructions=[
        'Return only the number.',
        'Write concise executable Python using the quantities shown. End with result = expression. Code only.',
        'Independently check the geometry, units or counting rule. Return a minimal Python script ending with result = expression. No Markdown.',
        'Write a second concise Python implementation, using coordinates or counting separate pieces if appropriate. Assign result. Output code only.',
        '写简短 Python 程序，先核对数量、单位和已知条件，再求题目要求的数值。末行赋值给 result。只输出代码。']
    payload=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(b).decode())),dict(type='text',text=p+'\n'+instructions[idx])]
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=payload)],temperature=(0.,0.,.2,.4,.6)[idx],
              max_tokens=160 if idx else 32,seed=6101*4099+idx+1,
              reasoning={'exclude':True},chat_template_kwargs=dict(enable_thinking=False),thinking_budget=0)
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    start=time.monotonic();r=dict(id=t['id'],index=idx,image_sha=digest(b))
    try:
        with api.open(req,timeout=80)as f:ret=json.load(f)
        c=ret['choices'][0]
        r.update(text=(c['message'].get('content')or '').strip(),tokens=ret['usage']['completion_tokens'],finish=c['finish_reason'])
    except Exception as e:r['error']=type(e).__name__
    r['wall']=round((time.monotonic()-start)*1000,1);return r
def main():
    assert __debug__ and str(D)=='/tmp/lmfs-v6-zhw-1224/final7'
    os.umask(0o077)
    path=D/'early.zip';assert digest(path.read_bytes())=='57a1b759d8af11a8707ada6db4153f90933564d6e9b5ce9b1932a231a0fa5dae'
    z=zipfile.ZipFile(path);items=json.loads(z.read('items.json'))
    assert len(items)==160 and all(set(t)=={'id','prompt','image'}and digest(z.read(t['image']))[:24]==t['id']for t in items)
    lease=(D.parent/'teacher.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    healthy();out=D/'teacher_early.jsonl';bad=0
    with out.open('x')as f:
        for i,t in enumerate(items):
            if now()>=datetime(2026,12,25,11,30,tzinfo=Z) or (D/'stop').exists():raise SystemExit(3)
            for idx in range(5):
                r=ask(t,z.read(t['image']),idx)
                print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
                bad=bad+1 if 'error' in r else 0
                if bad>=3:raise RuntimeError('teacher unavailable')
            if i%10==9:print(now(),'done',i+1,flush=True)
    healthy();print(now(),digest(out.read_bytes()),flush=True)
if __name__=='__main__':main()
