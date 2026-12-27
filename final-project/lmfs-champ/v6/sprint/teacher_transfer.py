"""Counterbalanced, vision-serial study of constrained output and optional reasoning budgets.
Only final answers and usage metadata are retained. No internal reasoning is requested.
"""
from pathlib import Path
import json,urllib.request,hashlib,base64,random,time,datetime
D=Path(__file__).resolve().parent
root=D/'sprint_transfer'
f=root/'tasks.json'
assert hashlib.sha256(f.read_bytes()).hexdigest()=='7806978cc9d72c0eaa3332562bbf40921c1064ce2e2b4acb24da30a39a4a4201'
allq={r['id']:r for r in json.loads(f.read_text())}
assert len(allq)==96 and all(set(i)=={'id','prompt','image'} for i in allq.values())
run=sorted(allq)
random.Random(219833).shuffle(run)
out=D/'sprint_transfer_out.jsonl'
api=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def one(idx,job,budget):
    p=job['prompt']
    path=(root/job['image']).resolve()
    assert path.is_relative_to(root.resolve())
    image=path.read_bytes()
    # Only visual facts are requested in the structured condition. The solver is independent.
    if budget==-1:
        # Format is selected only by the visible wording. No metadata or target hints.
        if 'adjacent angles' in p:
            prompt='Read the drawing. Copy only the two printed angle numbers in degrees. Give a flat JSON list containing the two integers. Do not include x or solve.'
        else:
            encoding='Use integer 1 for a blue square, 0 for a white square.' if 'percentage' in p else 'Copy each printed integer in its cell. Ignore fill color.'
            prompt='Transcribe every row of the grid from top to bottom, cells left to right. '+encoding+' Keep all rows and columns. Give a rectangular nested array ONLY, one inner array per row. Format example for a different 2 by 2 grid: [[1,2],[3,4]]. No other text.'
    elif budget==-2:
        prompt=p.removesuffix(' Give only the number.')+'\nWrite one concise executable Python program. Store the data read from the image in variables, calculate from those variables, and assign result at the end. Output code only, no imports, Markdown or explanation.'
    else:prompt='Return only a single decimal number, no units and no explanation.\n'+p
    uri='data:image/png;base64,'+base64.b64encode(image).decode()
    items=[dict(type='image_url',image_url=dict(url=uri)),dict(type='text',text=prompt)]
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=items)],temperature=0,seed=7401,
              max_tokens=160 if budget<0 else budget+48,thinking_budget=max(0,budget),reasoning={'exclude':True},
              chat_template_kwargs=dict(enable_thinking=budget>0))
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    r=dict(id=job['id'],idx=idx,arm={-2:'program',-1:'facts'}.get(budget,'answer'),budget=budget,image_sha256=hashlib.sha256(image).hexdigest())
    start=time.monotonic()
    try:
        with api.open(req,timeout=85) as s:ret=json.load(s)
        v=ret['choices'][0];u=ret['usage']
        r.update(finish=v['finish_reason'],answer=v['message'].get('content','').strip(),tokens=u['completion_tokens'],
             reasoning=u.get('completion_tokens_details',{}).get('reasoning_tokens',0))
    except Exception as e:r['error']=type(e).__name__
    r['wall_ms']=round((time.monotonic()-start)*1000,2)
    return r
with out.open('x') as fp:
    bad=0
    for i,rid in enumerate(run):
        if datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d%H%M')>='202612251200':raise SystemExit(2)
        modes=[0,320,-1,-2];n=0
        for t in modes[n:]+modes[:n]:
            v=one(i,allq[rid],t)
            bad=bad+1 if 'error' in v else 0
            print(json.dumps(v,ensure_ascii=False),file=fp,flush=True)
            if bad>=3:raise RuntimeError('teacher unavailable')
        if i%4==3:print('completed',i+1,'of',len(run),flush=True)
print('complete')
