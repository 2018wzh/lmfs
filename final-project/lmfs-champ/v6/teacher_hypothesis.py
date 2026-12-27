"""Train only. Build concise rule implementations with self-contained instructions."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone,timedelta
import json,time,urllib.request,hashlib,random
src=Path('/tmp/lmfs-v5-1223-zhw/train.jsonl')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
jobs=[x for x in map(json.loads,src.open()) if x['prefix']=='[PROGRAM]']
out=Path('arc_rules_then_code.jsonl')
done={x['id'] for x in map(json.loads,out.open()) if 'error' not in x} if out.exists() else set()
random.Random(63212).shuffle(jobs)
def run(row):
    if datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':
        raise RuntimeError('cutoff')
    prompt=row['prompt'].split('测试输入')[0].split('示例 1：')[-1]
    q='Identify the shared transformation of the public grid pairs. Check the input and output shapes and changes across all examples. State one general rule, as a compact English specification for a programmer, in 70 words or fewer. No solution grid or code.\nExamples:\n'+prompt
    body=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=q)],temperature=.18,max_tokens=145,chat_template_kwargs={'enable_thinking':False})
    c=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    instruction=body["messages"][0]["content"]
    for retry in range(2):
        try:
            body.update(messages=[dict(role='user',content=instruction)],max_tokens=145)
            with c.open(urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=80) as f:hint=json.load(f)['choices'][0]['message']['content']
            body.update(messages=[dict(role='user',content='Write a compact Python function def transform(grid): implementing a candidate rule for list-of-lists of integers. The proposed explanation may be wrong: check with these public pairs. Return a general function under 190 tokens. No imports except collections or itertools. No markdown.\nHypothesis: '+hint+'\nExamples:\n'+prompt)],max_tokens=350)
            with c.open(urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=80) as f:r=json.load(f)
            a=r['choices'][0]
            return dict(id=row['id'],hypothesis=hint,code=a['message']['content'],finish=a['finish_reason'])
        except Exception as e:
            if retry==1:return dict(id=row['id'],error=type(e).__name__)
            time.sleep(3)
todo=[r for r in jobs if r['id'] not in done]
with ThreadPoolExecutor(max_workers=4) as pool,out.open('a') as dst:
    for start in range(0,len(todo),24):
        batch=todo[start:start+24]
        err=0
        for x in as_completed([pool.submit(run,row) for row in batch]):
            rec=x.result()
            err+=int('error' in rec)
            print(json.dumps(rec,ensure_ascii=False),file=dst,flush=True)
        print('done',start+len(batch),len(todo),'errors',err,flush=True)
        if err>=4:raise RuntimeError('teacher failed')
