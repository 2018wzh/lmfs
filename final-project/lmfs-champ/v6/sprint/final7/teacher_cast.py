"""Inspect the first-token distribution, rotating labels while preserving all visual evidence."""
from teacher_grid import D,Z,healthy,now,api,digest
import urllib.request,json,os,fcntl,base64,time,math,zipfile,random,itertools
from datetime import datetime
LETTERS='ABCDEFGHI'
def ask(v,item,mode,shift,rev):
    b=v.read(item['images'][mode]+'.png')
    assert digest(b)==item['images'][mode]
    keys=list(range(9))
    if rev:keys.reverse()
    keys=keys[shift:]+keys[:shift]
    p='从两个可见局部猜角色，选择最相符的角色名。只输出选项字母 A 到 I。\n'+'\n'.join(LETTERS[j]+' '+item['names'][k]for j,k in enumerate(keys))+'\n答案：'
    payload=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(b).decode())),dict(type='text',text=p)]
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=payload)],temperature=0.,seed=77,max_tokens=1,logprobs=True,top_logprobs=20,
            reasoning={'exclude':True},chat_template_kwargs={'enable_thinking':False})
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    r=dict(id=item['key'],mode=mode,shift=shift,reverse=rev,order=keys)
    start=time.monotonic()
    try:
        with api.open(req,timeout=60)as f:z=json.load(f)
        c=z['choices'][0]
        values=c['logprobs']['content'][0]['top_logprobs']
        scores=[0.]*9
        for x in values:
            t=x['token'].strip()
            if len(t)==1 and t in LETTERS and math.isfinite(x['logprob']):scores[keys[LETTERS.index(t)]]+=math.exp(x['logprob'])
        r.update(mass=sum(scores),score=scores,covered=sum(v>0 for v in scores))
    except Exception as e:r['error']=type(e).__name__
    r['ms']=round((time.monotonic()-start)*1000,1)
    return r
def main():
    os.umask(0o077)
    p=D/'cast_check.zip'
    assert __debug__ and str(D)=='/tmp/lmfs-v6-zhw-1224/final7' and digest(p.read_bytes())=='e682348a80c4a50885fc79aeee733c2dc579291d12c6eb1409e4b29ec56cf285'
    lock=(D.parent/'teacher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    healthy();z=zipfile.ZipFile(p)
    records=json.loads(z.read('items.json'))
    assert len(records)==32 and all(set(t)=={'key','images','names'}for t in records)
    rng=random.Random(429);failures=0
    out=D/'cast_preds.jsonl'
    with out.open('x')as stream:
        for j,x in enumerate(records):
            runs=list(itertools.product(['original','neutral','enlarged'],(0,3,6),(False,True)))
            rng.shuffle(runs)
            for mode,shift,rev in runs:
                if now()>=datetime(2026,12,25,11,30,tzinfo=Z)or(D/'stop').exists():raise SystemExit(4)
                r=ask(z,x,mode,shift,rev)
                print(json.dumps(r),file=stream,flush=True)
                failures=failures+1 if 'error'in r else 0
                if failures>=3:raise RuntimeError('service unavailable')
            if j%4==3:print(now(),'done',j+1,flush=True)
    healthy();print(now(),digest(out.read_bytes()),flush=True)
if __name__=='__main__':main()
