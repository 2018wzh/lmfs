"""Train only. Build concise rule implementations with self-contained instructions."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone,timedelta
import json,time,urllib.request,hashlib,random
src=Path('/tmp/lmfs-v5-1223-zhw/train.jsonl')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
jobs=[x for x in map(json.loads,src.open()) if x['prefix']=='[PROGRAM]']
out=Path('arc_compact.jsonl')
done={x['id'] for x in map(json.loads,out.open()) if 'error' not in x} if out.exists() else set()
prior={j['id']:j for j in map(json.loads,open('arc_v6a.jsonl'))}
assert len(prior)==480
jobs=[r for r in jobs if prior[r['id']].get('finish')!='stop' or len(prior[r['id']].get('code',''))>410 or len(r['target'])>430]
random.Random(12247).shuffle(jobs)
def run(row):
    if datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':
        raise RuntimeError('cutoff')
    prompt=row['prompt'].split('测试输入')[0].split('示例 1：')[-1]
    q='Rewrite a training reference solution to a smaller general-purpose transform(grid). Make a SHORT executable Python solution (target 125 tokens, 6 lines) that works for new inputs including rectangular shapes. Use direct operations, not comments, constants from examples, imports or markdown. Return only the function, no prose. Preserve the transformation exactly.\nSpecification: '+row['meta']['description']+'\nOriginal training solution:\n'+row['target']+'\n'
    body=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=q)],temperature=.25,max_tokens=300,chat_template_kwargs={'enable_thinking':False})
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
