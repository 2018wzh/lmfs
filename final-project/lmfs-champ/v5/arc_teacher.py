import json,urllib.request,concurrent.futures,re,time,sys
from pathlib import Path
src=[r for r in map(json.loads,open('train.jsonl')) if r['prefix']=='[PROGRAM]']
guided='--guided' in sys.argv
out=Path('arc_guided.jsonl' if guided else 'arc_teacher.jsonl')
seen={r['id'] for r in map(json.loads,out.open())} if out.exists() else set()
def solve(r):
    samples=r['prompt'].split('测试输入')[0].split('示例 1：')[-1]
    p="Infer the transformation of these digit grids. Return only a short standard-library Python function def transform(grid): accepting and returning lists of lists of integers. Do not hardcode grids. No markdown.\nExample 1:\n"+samples
    if guided:
        p="Implement the following rule for rectangular Python list-of-list integer grids. Return only Python code defining transform(grid), no prose, no markdown, no external packages. Prefer a short clear implementation.\nRule: "+r['meta']['description']+"\nExamples:\n"+samples
    body=dict(model='qwen4-35b-a3b',temperature=0.2,max_tokens=512,chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role='user',content=p)])
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    for i in range(3):
        try:
            ch=json.load(urllib.request.urlopen(req,timeout=80))['choices'][0]
            return dict(id=r['id'],code=ch['message']['content'],finish=ch['finish_reason'])
        except Exception:
            if i==2:raise
            time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(4) as pool,out.open('a') as f:
    for i,ans in enumerate(pool.map(solve,[r for r in src if r['id'] not in seen]),1):
        print(json.dumps(ans,ensure_ascii=False),file=f,flush=True)
        if i%32==0:print(i,len(src))
print('done')
