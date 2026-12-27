"""Train only. Build concise rule implementations with self-contained instructions."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone,timedelta
import json,time,urllib.request,hashlib,random
src=Path('/tmp/lmfs-v5-1223-zhw/train.jsonl')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
jobs=[x for x in map(json.loads,src.open()) if x['prefix']=='[PROGRAM]']
out=Path('arc_v6a.jsonl')
done={x['id'] for x in map(json.loads,out.open()) if 'error' not in x} if out.exists() else set()
random.Random(12246).shuffle(jobs)
def run(row):
    if datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':
        raise RuntimeError('cutoff')
    prompt=row['prompt'].split('测试输入')[0].split('示例 1：')[-1]
    q='Write a short Python function def transform(grid): for a list of lists of integers. You are implementing a reusable rule. Make it general, including rectangular grids and empty regions. No data tables, test cases or markdown. Use Python builtins and simple loops or list comprehensions, no external packages. Keep it within 190 tokens. Infer all constants from the rule or training examples. Rule: '+row['meta']['description']+'\nPublic examples:\n'+prompt
    body=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=q)],temperature=.36,max_tokens=320,chat_template_kwargs={'enable_thinking':False})
    c=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for retry in range(2):
        try:
            with c.open(urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=80) as f:r=json.load(f)
            a=r['choices'][0]
            return dict(id=row['id'],code=a['message']['content'],finish=a['finish_reason'])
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
