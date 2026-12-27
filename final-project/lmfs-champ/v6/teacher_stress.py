"""Synthetic input grids only. No task-bank data, labels, code generation or student queries."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
import json,urllib.request,re,time
dest=Path('stress_inputs.jsonl')
now=lambda:datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M')
motifs=['a diagonal pair of offset markers','intersecting horizontal and vertical lines',
 'a hollow rectangle with a gap and a smaller filled one','separated patches with tied sizes',
 'a staircase and several isolated markers','a stripe around an empty central column',
 'a checkerboard with one altered corner','multiple repeated but asymmetric components',
 'two intersecting diagonal lines with two different colors','one rare marker and several background objects',
 'three islands containing small holes','sparse single cells arranged in two diagonals']
def item(idx):
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    size=6+3*(idx//12%2)
    q=f"Make one original abstract pixel puzzle INPUT, a {size} by {size} square. Use 0 as the background and 1 to 5 as foreground colors. Draw {motifs[idx%12]}. Vary the placement and the colors. Output {size} lines of exactly {size} digits each; no spaces or explanation."
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(dict(
        model='qwen4-35b-a3b',messages=[dict(role='user',content=q)],temperature=.8,seed=122400+idx,
        max_tokens=156,chat_template_kwargs=dict(enable_thinking=False))).encode(),{'Content-Type':'application/json'})
    try:
        with op.open(req,timeout=45) as stream:r=json.load(stream)['choices'][0]['message']['content']
        lines=[s.strip() for s in r.strip().splitlines()]
        ok=len(lines)==size and all(re.fullmatch('[0-5]{'+str(size)+'}',s) for s in lines)
        return dict(id=idx,size=size,pattern=idx%12,grid=[list(map(int,l)) for l in lines] if ok else None)
    except Exception as ex:return dict(id=idx,error=type(ex).__name__)
if __name__=='__main__':
    assert now()<'202612251200'
    with ThreadPoolExecutor(max_workers=3) as pool, dest.open('x') as f:
        for base in range(0,120,12):
            if now()>='202612251200':break
            rows=list(pool.map(item,range(base,base+12)))
            for r in rows:print(json.dumps(r),file=f,flush=True)
            print(base+12,sum(bool(r.get('grid')) for r in rows),flush=True)
            if sum('error' in r for r in rows)>=2:raise SystemExit('stop')
