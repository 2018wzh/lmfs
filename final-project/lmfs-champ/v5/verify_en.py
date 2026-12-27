"""Re-solve translated training questions without the answer or original text."""
from pathlib import Path
import json,urllib.request,base64,time
d={r['id']:r for r in map(json.loads,open('teacher.jsonl')) if r.get('en')}
out=Path('en_solutions.jsonl')
seen={r['id'] for r in map(json.loads,out.open())} if out.exists() else set()
for r in map(json.loads,open('train.jsonl')):
    if r['id'] not in d or r['id'] in seen:continue
    en=d[r['id']]['en']
    img=base64.b64encode(Path(r['image']).read_bytes()).decode()
    prompt='[CALC]\n'+en+'\n用 Python 标准库写可执行计算脚本，最后一行是数值表达式或 result 变量，只输出代码。'
    body=dict(model='qwen4-35b-a3b',max_tokens=768,temperature=0,chat_template_kwargs=dict(enable_thinking=False),
        messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+img)),dict(type='text',text=prompt)])])
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    for i in range(3):
        try:
            choice=json.load(urllib.request.urlopen(req,timeout=90))['choices'][0]
            break
        except Exception:
            if i==2:raise
            time.sleep(3)
    with out.open('a') as f:print(json.dumps(dict(id=r['id'],en=en,code=choice['message']['content'],finish=choice['finish_reason']),ensure_ascii=False),file=f)
    seen.add(r['id'])
    if len(seen)%32==0:print(len(seen))
print('done',len(seen))
