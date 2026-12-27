"""Counterbalanced direct/short/medium/long training trials, no reasoning content retained.
Only the zero-budget first pass records scalar confidence, for an offline trigger experiment.
"""
from teacher_grid import D,Z,healthy,now,api,digest
import os,fcntl,json,hashlib,statistics,math,zipfile,time,random,base64,urllib.request
from datetime import datetime
def ask(t,z,budget):
    k=t['task']
    msg=[]
    if k=='picture':
        content=z.read(t['image'])
        assert digest(content).startswith(t['id'])
        msg.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(content).decode())))
    msg.append(dict(type='text',text=t['prompt']))
    cap=(512 if k=='poem'else 48)+budget
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=msg)],temperature=0.,seed=79241,max_tokens=cap,
              thinking_budget=budget,reasoning={'exclude':True},chat_template_kwargs=dict(enable_thinking=budget>0))
    if budget==0:data.update(logprobs=True,top_logprobs=2)
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    r=dict(id=t['id'],task=k,cap=cap,budget=budget,prompt_sha=digest(t['prompt'].encode()))
    start=time.monotonic()
    try:
        with api.open(req,timeout=140)as f:ret=json.load(f)
        c=ret['choices'][0];u=ret['usage']
        r.update(answer=(c['message'].get('content')or '').strip(),tokens=u['completion_tokens'],finish=c['finish_reason'],
                 reported_thinking=(u.get('completion_tokens_details')or {}).get('reasoning_tokens'))
        if budget==0:
            # No token strings go into the confidence record.
            values=(c.get('logprobs') or {}).get('content') or []
            p=[math.exp(float(x['logprob']))for x in values]
            margins=[math.exp(x['top_logprobs'][0]['logprob'])-math.exp(x['top_logprobs'][1]['logprob'])for x in values if len(x['top_logprobs'])==2]
            if p and all(math.isfinite(v)for v in p):
                r.update(mean_confidence=statistics.mean(p),lowest_confidence=min(p),head_confidence=statistics.mean(p[:4]),minimum_margin=min(margins)if margins else None)
    except Exception as e:r['error']=type(e).__name__
    r['ms']=round(1000*(time.monotonic()-start),1)
    return r
def main():
    os.umask(0o077)
    assert __debug__ and str(D)=='/tmp/lmfs-v6-zhw-1224/final7'
    picture=D/'picture_train.zip';other=D/'aux_prompts.json'
    assert digest(picture.read_bytes())=='ece56d0f731e098f5f0ad6935ff44fa07317896cf349db6969fbe94b725f52e1'
    assert digest(other.read_bytes())=='9dc4c08a0e2bb2202dd862d72e45c572a9f140f41813c53ea71ebf945431b26e'
    z=zipfile.ZipFile(picture)
    data=[dict(t,task='picture')for t in json.loads(z.read('inputs.json'))]
    data.extend(dict(t,task=t['task'].lower()) for t in json.loads(other.read_bytes()) if t['task'] in ('RIDDLE','POEM'))
    assert len(data)==len({r['id']for r in data})==453
    random.Random(441738).shuffle(data)
    lock=(D.parent/'teacher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    healthy();out=D/'curve_responses.jsonl'
    seen=set()
    if out.exists():seen={(r['id'],r['budget'])for r in map(json.loads,out.read_bytes().splitlines())}
    bad=0
    modes=[0,128,320,896]
    with out.open('a')as f:
        for j,t in enumerate(data):
            i=j%4
            for budget in modes[i:]+modes[:i]:
                if (t['id'],budget)in seen:continue
                if now()>=datetime(2026,12,25,11,30,tzinfo=Z)or(D/'stop').exists():raise SystemExit(4)
                r=ask(t,z,budget)
                print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
                bad=bad+1 if 'error'in r else 0
                if bad>=3:raise RuntimeError('teacher unavailable')
            if j%10==9:print(now(),'done',j+1,flush=True)
    healthy();print(now(),digest(out.read_bytes()),flush=True)
if __name__=='__main__':main()
