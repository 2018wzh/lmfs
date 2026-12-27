"""Sparse image-conditioned output scores. A separate offline grader holds paired labels."""
from teacher_grid import D,Z,healthy,now,api,digest
import urllib.request,json,os,fcntl,base64,time,math,zipfile,random,itertools
from datetime import datetime
def ask(z,t,arm):
    b=z.read('images/'+t['image']+'.png');assert digest(b)==t['image']
    uri='data:image/png;base64,'+base64.b64encode(b).decode()
    task='Use 1 for blue or 0 for white.' if t['binary']else 'Read the printed digit. Ignore shading.'
    if arm=='row':
        p=f"Look at the grid. Count from 1 at the top left. Read row {t['row']} from the top, column {t['col']} from the left. "
    elif arm=='col':
        p=f"The grid has {t['w']} columns and {t['h']} rows. In column {t['col']} counting from the left, find cell {t['row']} from the top. Count from 1. "
    else:
        p=f"逐格读取这张 {t['h']} 行 {t['w']} 列的表格，以左上角为第 1 行第 1 列。只回答第 {t['row']} 行第 {t['col']} 列的值。"
    p+=task+' Reply with a single ASCII digit only.'
    items=[dict(type='image_url',image_url=dict(url=uri)),dict(type='text',text=p)]
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=items)],max_tokens=1,temperature=0.,seed=8051,
        logprobs=True,top_logprobs=20,reasoning={'exclude':True},chat_template_kwargs={'enable_thinking':False})
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    r=dict(id=t['id'],arm=arm,prompt_sha=digest(p.encode()),image=t['image'])
    start=time.monotonic()
    try:
        with api.open(req,timeout=60)as f:c=json.load(f)['choices'][0]
        candidates=c['logprobs']['content'][0]['top_logprobs']
        score=[0.]*10
        for item in candidates:
            v=item['token'].strip()
            if len(v)==1 and v in '0123456789'and math.isfinite(item['logprob']):score[int(v)]+=math.exp(item['logprob'])
        raw=(c['message'].get('content')or '').strip()
        r.update(mass=sum(score),digits=score,decision=int(raw)if len(raw)==1 and raw in '0123456789'else None)
    except Exception as e:r['error']=type(e).__name__
    r['ms']=round((time.monotonic()-start)*1000,1)
    return r
def main():
    os.umask(0o077)
    assert __debug__ and str(D)=='/tmp/lmfs-v6-zhw-1224/final7'
    p=D/'cell_inputs.json';zpath=D/'h75/teacher_inputs.zip'
    assert digest(p.read_bytes())=='29c3d9bee7df218d41b2fa9823e7505bbc0d45b1c37a52a33382e663e2c1cdbc'
    assert digest(zpath.read_bytes())=='f40122aefafd9d63fddcfd782217dcbf3df83a5716b4f52e6fec23ae5d984076'
    z=zipfile.ZipFile(zpath)
    data=json.loads(p.read_bytes());assert len(data)==500 and all(set(r)=={'id','image','row','col','h','w','binary'}for r in data)
    lock=(D.parent/'teacher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    healthy()
    out=D/'cell_probs.jsonl';modes=['row','col','cn'];bad=0
    with out.open('x')as f:
        for i,t in enumerate(data):
            j=i%3
            for mode in modes[j:]+modes[:j]:
                if now()>=datetime(2026,12,25,11,30,tzinfo=Z)or(D/'stop').exists():raise SystemExit(4)
                r=ask(z,t,mode)
                print(json.dumps(r),file=f,flush=True)
                bad=bad+1 if 'error'in r else 0
                if bad>=3:raise RuntimeError('service unavailable')
            if i%25==24:print(now(),'completed',i+1,flush=True)
    healthy();print(now(),digest(out.read_bytes()),flush=True)
if __name__=='__main__':main()
