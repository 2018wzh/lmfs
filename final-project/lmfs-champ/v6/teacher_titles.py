"""Offline train-only public text cues for the distinct P305 experiment. Never send task-bank examples."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib,json,random,time,urllib.request
from datetime import datetime, timezone,timedelta
source=Path('teacher_cues.json')
assert hashlib.sha256(source.read_bytes()).hexdigest()=='3c09ba10087b4a54deb87a39ae683c80b2514ff372a331c7ec27c4a1c066d1c8'
rows=json.loads(source.read_text())
assert len(rows)==2135
dst=Path('title_output.jsonl')
done={r['id'] for r in map(json.loads,dst.open()) if not r.get('error')} if dst.exists() else set()
def ask(q,temp=0,n=40):
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=q)],temperature=temp,max_tokens=n,chat_template_kwargs=dict(enable_thinking=False))
    query=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    c=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with c.open(query,timeout=70) as response:v=json.load(response)['choices'][0]
    return v['message']['content'].strip() if v['finish_reason']=='stop' else ''
def solve(r):
    item={'id':r['id']}
    try:
        item['title']=ask('根据这段公开古诗片段，给出《诗经》中的篇名。只输出篇名本身，不加分类、标点或说明。片段：'+r['cue'],0,40)
        item['first']=ask('凭记忆辨认《诗经》原诗，给出该篇从第一句开头起的六个汉字，不要题名和标点。片段：'+r['cue'],0,52)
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
