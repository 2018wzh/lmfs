"""Offline train-only public text cues for the distinct P305 experiment. Never send task-bank examples."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib,json,random,time,urllib.request
from datetime import datetime, timezone,timedelta
source=Path('teacher_cues.json')
assert hashlib.sha256(source.read_bytes()).hexdigest()=='3c09ba10087b4a54deb87a39ae683c80b2514ff372a331c7ec27c4a1c066d1c8'
rows=json.loads(source.read_text())
assert len(rows)==2135
dst=Path('title_compare.jsonl')
done={r['id'] for r in map(json.loads,dst.open()) if not r.get('error')} if dst.exists() else set()
proposed={x['id']:x.get('title','') for x in map(json.loads,open('title_output.jsonl'))}
assert set(proposed)=={x['id'] for x in rows}
def verse(q):
    c=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=q)],temperature=0,max_tokens=144,stop=['\n'],chat_template_kwargs=dict(enable_thinking=False))
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    with c.open(req,timeout=65) as f:r=json.load(f)['choices'][0]
    return {'text':r['message']['content'].strip(),'finish':r['finish_reason']}
def solve(r):
    item={'id':r['id']}
    try:
        t=proposed[r['id']].strip().split('\n')[0].strip('《》 ')
        query='请写出包含“'+r['cue']+'”的《诗经》原诗开头两句，从全篇第一个汉字开始。只给原文一行，不要写篇名、引号和任何解释。'
        item['direct']=verse(query)
        if 1<=len(t)<=12 and all('一'<=c<='鿿' or c in '·' for c in t):
            item['with_guess']=verse('猜测篇名为《'+t+'》，也可能猜错了。'+query)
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
