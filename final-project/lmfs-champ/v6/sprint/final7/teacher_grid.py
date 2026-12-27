"""Training images only. No answer, checker or evaluation data goes to the teacher."""
from pathlib import Path
from zipfile import ZipFile
from datetime import datetime,timezone,timedelta
from hashlib import sha256
import json,random,urllib.request,base64,time,fcntl,os
D=Path(__file__).resolve().parent
Z=timezone(timedelta(hours=8))
def now():return datetime.now(Z)
def digest(b):return sha256(b).hexdigest()
api=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def healthy():
    with api.open('http://127.0.0.1:18080/health',timeout=6)as s:
        assert json.load(s)['status']=='ok'
def ask(item,blob,mode,budget):
    prompt=item['prompt']
    task=prompt.removesuffix(' Give only the number.')
    if mode=='facts':
        rule='Use 1 for blue and 0 for white.' if 'blue' in task else 'Each printed number is one cell. Ignore shading.'
        text='Transcribe the entire grid as a nested JSON array of integers, one array per row from top to bottom, cells left to right. '+rule+' Output only the array.'
    elif mode=='program':
        text=task+'\nWrite a compact executable Python script. Record all observed cells in a matrix first, then compute the requested quantity from the matrix. Use 1 for blue and 0 for white if needed. Assign result at the end. No imports, comments, Markdown or explanation. Use at most 150 output tokens.'
    else:text='Return a single number. No units, no explanation.\n'+prompt
    uri='data:image/png;base64,'+base64.b64encode(blob).decode()
    msg=[dict(type='image_url',image_url={'url':uri}),dict(type='text',text=text)]
    cap=160+budget
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=msg)],temperature=0.,seed=7551,max_tokens=cap,
              reasoning={'exclude':True},thinking_budget=budget,chat_template_kwargs=dict(enable_thinking=budget>0))
    r=dict(id=item['id'],sha=digest(blob),arm=mode,budget=budget,cap=cap,prompt_sha=digest(text.encode()))
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    start=time.monotonic()
    try:
        with api.open(req,timeout=110)as f:response=json.load(f)
        c=response['choices'][0];u=response['usage']
        r.update(answer=(c['message'].get('content')or '').strip(),tokens=u['completion_tokens'],finish=c['finish_reason'],
                 reported_thinking=(u.get('completion_tokens_details')or {}).get('reasoning_tokens'))
    except Exception as e:r.update(error=type(e).__name__)
    r.update(wall_ms=round(1000*(time.monotonic()-start),1))
    return r
def run():
    assert __debug__ and D==Path('/tmp/lmfs-v6-zhw-1224/final7')
    os.umask(0o077)
    lock=(D.parent/'teacher.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    healthy()
    src=D/'grid_train.zip'
    assert digest(src.read_bytes())=='d59455dfb472006b3519cf806a60ea6aae5e98168f528c2e84f95f50aed2b8ed'
    z=ZipFile(src)
    items=json.loads(z.read('inputs.json'))
    assert len(items)==len({r['id']for r in items})==256
    assert len(z.namelist())==257 and z.testzip() is None
    for r in items:
        assert set(r)=={'id','prompt','image'} and r['image']=='images/'+r['id']+'.png'
        assert digest(z.read(r['image']))[:24]==r['id']
    random.Random(2867).shuffle(items)
    modes=[('answer',0),('facts',0),('program',0),('answer',320),('program',320)]
    out=D/'grid_out.jsonl'
    completed=set()
    if out.exists():
        for l in out.read_text().splitlines():
            r=json.loads(l);completed.add((r['id'],r['arm'],r['budget']))
    print(now(),'begin',len(completed),flush=True)
    errors=0
    with out.open('a') as f:
        for j,item in enumerate(items):
            shift=j%len(modes)
            for mode,budget in modes[shift:]+modes[:shift]:
                if (item['id'],mode,budget)in completed:continue
                if now()>=datetime(2026,12,25,11,30,tzinfo=Z) or (D/'stop').exists():raise SystemExit(4)
                r=ask(item,z.read(item['image']),mode,budget)
                print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
                errors=errors+1 if 'error' in r else 0
                if errors>=3:raise RuntimeError('teacher service errors')
            if j%4==3:print(now(),'complete',j+1,flush=True)
    healthy()
    print(now(),'complete batch',digest(out.read_bytes()),flush=True)
if __name__=='__main__':run()
