"""Draft independent black-box tests from training specifications. No solution or reference tests."""
from teacher_grid import D,Z,digest,api,healthy,now
from datetime import datetime
import fcntl,json,time,urllib.request,os,re
def ask(t,mode):
    prompt=t['prompt'].partition('要求实现的函数签名：')[0].strip()
    signature=re.search(r'def [a-zA-Z]\w*\([^()\n]*\):',t['prompt'])
    assert signature
    mode_text=dict(normal='Select ordinary inputs.',edge='Target edge cases within the stated input domain. Use distinct valid inputs.',
        contrast='Target plausible implementation mistakes such as off-by-one errors, duplicates, ties or reversed ordering. Choose inputs where they matter.',
        audit='Target plausible implementation mistakes such as off-by-one errors, duplicates, ties or reversed ordering. Choose inputs where they matter.')[mode]
    p=prompt+'\nPython signature:\n'+signature[0]+'\n'+mode_text+' Write only three independent unit tests. Each line must be assert name(literal_arguments) == literal_result using the required function name. No function body, explanations, Markdown, or imports. Derive the expected value independently for every case.'
    budget=640 if mode=='audit' else 0
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=p)],temperature=0.,seed=7594,max_tokens=256+budget,reasoning={'exclude':True},thinking_budget=budget,
              chat_template_kwargs=dict(enable_thinking=budget>0))
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    r=dict(id=t['id'],arm=mode,prompt_sha=digest(p.encode()),budget=budget)
    start=time.monotonic()
    try:
        with api.open(req,timeout=110)as f:ret=json.load(f)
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
    p=D/'aux_prompts.json'
    assert digest(p.read_bytes())=='9dc4c08a0e2bb2202dd862d72e45c572a9f140f41813c53ea71ebf945431b26e'
    rows=[r for r in json.loads(p.read_bytes())if r['task']=='CODE']
    assert len(rows)==89 and all('要求实现的函数签名：'in t['prompt']and re.search(r'def [a-zA-Z]\w*\([^()\n]*\):',t['prompt'])for t in rows)
    modes=['normal','edge','contrast','audit']
    out=D/'case_predictions.jsonl';errors=0
    with out.open('x')as f:
        for j,t in enumerate(rows):
            i=j%4
            for arm in modes[i:]+modes[:i]:
                if now()>=datetime(2026,12,25,11,30,tzinfo=Z)or(D/'stop').exists():raise SystemExit(4)
                r=ask(t,arm)
                print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
                errors=errors+1 if 'error'in r else 0
                if errors>=3:raise RuntimeError('teacher unavailable')
            if j%5==4:print(now(),'done',j+1,flush=True)
    healthy();print(now(),digest(out.read_bytes()),flush=True)
if __name__=='__main__':main()
