"""Training-side top-two, two-order probe. No answer files or evaluation prompts."""
from pathlib import Path
import json,base64,urllib.request,subprocess,time,hashlib,math,sys,re
from datetime import datetime,timezone,timedelta
root=Path(__file__).resolve().parent/'aot'
jobs=json.loads((root/'requests.json').read_text())
assert len(jobs)==110 and all(set(j)=={'id','file','first','prompt','shifted'} for j in jobs)
dest=root/'duels.jsonl'
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def render(path,keep):
    assert path.is_file() and path.resolve().parent==root
    if len(keep)==9:return path.read_bytes()
    shapes=[]
    for t in range(1,10):
        if t in keep:continue
        row,col=divmod(t-1,3)
        x=128*col;y=128*row
        shapes.append(f'rectangle {x},{y} {x+127},{y+127}')
    return subprocess.check_output(['convert',str(path),'-fill','#142236','-draw',' '.join(shapes),'png24:-'],timeout=10)

def call(prompt,image):
    uri='data:image/png;base64,'+base64.b64encode(image).decode()
    items=[dict(type='image_url',image_url=dict(url=uri)),dict(type='text',text=prompt)]
    payload=dict(model='qwen4-35b-a3b',temperature=0,logprobs=True,top_logprobs=20,
        messages=[dict(role='user',content=items)],max_tokens=3,chat_template_kwargs=dict(enable_thinking=False))
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    with http.open(req,timeout=55) as f:r=json.load(f)['choices'][0]
    scores={}
    lp=(r.get('logprobs') or {}).get('content') or []
    if lp:scores={it['token']:it['logprob'] for it in lp[0]['top_logprobs'] if it['token'] in list('ABCDEFGHI') and math.isfinite(it['logprob'])}
    return dict(answer=r['message']['content'].strip(),lp=scores)

letters="ABCDEFGHI"
orders=['123456789','974812635']
rows={(r['id'],r['tiles'],r['shift']):r for src in ['rollouts.jsonl','second_view.jsonl']
      for r in map(json.loads,(root/src).open()) if not r.get('error')}
with dest.open('x') as f:
    count=0
    for j in jobs:
        names=re.findall(r'^[A-I] (.+)$',j['prompt'],re.M)
        assert len(names)==9
        for start in (j['first'],1+(j['first']+3)%9):
            if datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':raise SystemExit(20)
            tiles=[start,5 if start!=5 else 2]
            seq=''.join(map(str,tiles))
            guesses=[rows.get((j['id'],seq,k),{}).get('lp',{}) for k in (0,1)]
            if any(len(x)!=9 for x in guesses):continue
            logits=[sum(x[letters[o.index(str(k+1))]] for x,o in zip(guesses,orders))/2 for k in range(9)]
            pair=sorted(range(9),key=lambda x:-logits[x])[:2]
            img=render(root/j['file'],tiles)
            decisions=[]
            for a,b in (pair,pair[::-1]):
                prompt='[CAST]\n请按已经显示的格子判断角色，比较能看见的特征，只在两个候选中选择。\nA '+names[a]+'\nB '+names[b]+'\n仅输出一个 A-B 字母。\n答案：'
                res=call(prompt,img)
                lp=res['lp']
                decisions.append(dict(winner=a if res['answer']=='A' else b if res['answer']=='B' else -1,
                    margin=abs(lp['A']-lp['B']) if 'A' in lp and 'B' in lp else None))
            print(json.dumps(dict(id=j['id'],tiles=seq,top=pair,gap=logits[pair[0]]-logits[pair[1]],votes=decisions)),file=f,flush=True)
            count+=1
        if count%20==0:print('completed',count,flush=True)
print('done',count)
