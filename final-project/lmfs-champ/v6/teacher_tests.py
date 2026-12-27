"""Offline train-only boundary-check generation for verified training tasks. Never send task-bank examples."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib,json,random,time,urllib.request
from datetime import datetime, timezone,timedelta
source=Path('/tmp/lmfs-v5-1223-zhw/challenge/challenge.jsonl')
assert hashlib.sha256(source.read_bytes()).hexdigest()=='337dce30a7d41a1225ef36e67687dc8cd7bd0a2fe36be2400ea8ec7f77322b1f'
rows=[r for r in map(json.loads,source.open())]
assert len(rows)==388
dst=Path('code_boundary.jsonl')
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
        item['tests']=ask('Write up to four small Python assertions for this specification. Include boundary conditions, ties, and edge cases that separate plausible algorithms. Only use valid inputs allowed by the question. Each line: assert function(literal_argument) == literal_expected. Use the correct signature; no explanations or Markdown, loops or imports.\n'+p,.2,270)
        item['plain']=ask('Write one short reference Python implementation using an obvious direct algorithm. Prefer correctness for small legal inputs. Keep the specified function name. No imports except math. Return only code.\n'+p,.12,240)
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
