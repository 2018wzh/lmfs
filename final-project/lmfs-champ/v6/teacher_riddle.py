"""Offline train-only paraphrase and independent recovery. Never send task-bank examples."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib,json,random,time,urllib.request
from datetime import datetime, timezone,timedelta
source=Path('/tmp/lmfs-v5-1223-zhw/train.jsonl')
assert hashlib.sha256(source.read_bytes()).hexdigest()=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
rows=[r for r in map(json.loads,source.open()) if r['prefix']=='[RIDDLE]']
assert len(rows)==426
dst=Path('riddle_twin.jsonl')
done={r['id'] for r in map(json.loads,dst.open()) if not r.get('error')} if dst.exists() else set()
def ask(q,temp=0,n=40):
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=q)],temperature=temp,max_tokens=n,chat_template_kwargs=dict(enable_thinking=False))
    query=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    c=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with c.open(query,timeout=70) as response:v=json.load(response)['choices'][0]
    return v['message']['content'].strip() if v['finish_reason']=='stop' else ''
def solve(r):
    p=r['prompt'].split('\n',1)[1].strip()
    item={'id':r['id']}
    try:
        item['direct']=ask(p)
        item['candidate']=ask('给独立原创训练题换一种简短的问法。精确保留事实、否定和双关，谜底要不变，不泄露谜底，不要解答。如无法改写输出空。只输出中文谜面。\n'+p,.45,132)
        if item['candidate']:
            item['second']=ask('想出最贴切的答案，仅回答简短谜底，禁止解释。\n'+item['candidate'],.1)
        item['third']=ask('注意汉语谐音、歧义和隐藏前提。只输出一个最短答案。\n'+p,.2)
    except Exception as e:item['error']=type(e).__name__
    return item
todo=[r for r in rows if r['id'] not in done]
random.Random(611).shuffle(todo)
with ThreadPoolExecutor(max_workers=4) as workers, dst.open('a') as f:
    for start in range(0,len(todo),24):
        if datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':break
        count=0
        for fut in as_completed([workers.submit(solve,r) for r in todo[start:start+24]]):
            item=fut.result();count+=int('error' in item)
            print(json.dumps(item,ensure_ascii=False),file=f,flush=True)
        print('finished',min(len(todo),start+24),len(todo),'errors',count,flush=True)
        if count>=3:raise RuntimeError('teacher not ready')
