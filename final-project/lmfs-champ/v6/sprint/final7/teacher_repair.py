"""Same draft, matched seed and length, with or without one verifier observation."""
from teacher_grid import D,Z,digest,api,healthy,now
from datetime import datetime
import fcntl,json,time,urllib.request,os
def attempt(t,arm):
    fb=t['feedback']
    if fb.startswith('first_mismatch_'):hint='The first disagreement was public example '+fb.split('_')[-1]+' (numbering starts at 1).'
    else:hint={'pass':'All available example tests passed. Avoid unnecessary changes.','runtime':'The program raised an error or did not return a valid grid.','truncated':'The draft was cut off. Use a shorter implementation.','invalid':'The draft did not pass the static code check.','tests_failed':'A test did not pass.'}[fb]
    spec='Return only a complete, runnable Python implementation. No Markdown, examples, comments or explanation.'
    if t['task']=='PROGRAM':
        spec+=' The function transform(grid) accepts and returns a rectangular list of lists of integers. Learn the general rule from every example. No hard-coded answers.'
    cap=448 if t['task']=='CODE' else 768
    if arm=='from_scratch':
        history=[{'role':'user','content':t['prompt']+'\n'+spec}]
    else:
        review='Review and revise the draft. '+(hint if arm=='feedback'else 'Check it against the original specification.')+' '+spec
        history=[{'role':'user','content':t['prompt']},{'role':'assistant','content':t['draft']or ' '},{'role':'user','content':review}]
    data=dict(model='qwen4-35b-a3b',messages=history,temperature=0.,seed=7552,max_tokens=cap+1024,
              reasoning={'exclude':True},thinking_budget=1024,chat_template_kwargs=dict(enable_thinking=True))
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    r=dict(id=t['id'],task=t['task'],arm=arm,cap=cap+1024,budget=1024,feedback=t['feedback'] if arm=='feedback'else None)
    start=time.monotonic()
    try:
        with api.open(req,timeout=120)as f:ret=json.load(f)
        c=ret['choices'][0];u=ret['usage']
        r.update(answer=(c['message'].get('content')or '').strip(),tokens=u['completion_tokens'],finish=c['finish_reason'],
                 reported_thinking=(u.get('completion_tokens_details')or {}).get('reasoning_tokens'))
    except Exception as e:r['error']=type(e).__name__
    r['ms']=round(1000*(time.monotonic()-start),1)
    return r
def main():
    os.umask(0o077)
    assert __debug__ and str(D)=='/tmp/lmfs-v6-zhw-1224/final7'
    lock=(D.parent/'teacher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    healthy()
    p=D/'repair_inputs.json'
    assert digest(p.read_bytes())=='812be22e03819f76ee3e803c06cd45afcf8f785e2b7a3df2ad750f1ff611acdb'
    rows=json.loads(p.read_bytes());assert len(rows)==149
    assert all(set(r)=={'id','prompt','task','draft','feedback'}and r['task']in('CODE','PROGRAM')for r in rows)
    modes=['feedback','self','from_scratch']
    out=D/'repair_predictions.jsonl';errors=0
    exists=set()
    if out.exists():exists={(r['id'],r['arm'])for r in map(json.loads,out.read_bytes().splitlines())}
    with out.open('a')as f:
        for j,t in enumerate(rows):
            i=j%3
            for arm in modes[i:]+modes[:i]:
                if (t['id'],arm)in exists:continue
                if now()>=datetime(2026,12,25,11,30,tzinfo=Z)or(D/'stop').exists():raise SystemExit(4)
                r=attempt(t,arm)
                print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
                errors=errors+1 if 'error'in r else 0
                if errors>=3:raise RuntimeError('teacher unavailable')
            if j%5==4:print(now(),'done',j+1,flush=True)
    healthy();print(now(),digest(out.read_bytes()),flush=True)
if __name__=='__main__':main()
