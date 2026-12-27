"""Training-only task study. The only retained generation is visible final content."""
from teacher_grid import D,Z,now,healthy,api,digest
from datetime import datetime
import os,zipfile,fcntl,json,base64,urllib.request,time
ADD={
    'GRID':'\n按示例格式只给测试输出矩阵，每行紧凑数字，不加括号或解释。',
    'CODE':'','PROGRAM':'','CAST':'','POEM':'','RIDDLE':''}
GUIDE={
    'GRID':'先核对所有示例的行列变化和颜色映射，规则须同时符合所有示例。',
    'PROGRAM':'逐个检验公开的输入输出示例，保留能解释全部示例的同一规则。函数不得识别样例本身。',
    'CODE':'检查空输入、最小有效输入、相等值、重复值和有序边界。只提交与题目签名相同的实现。',
    'CAST':'结合仅有的两个可见格，从轮廓、服饰和配色三个方面检查候选。遮挡处没有证据。仅给一个字母。',
    'POEM':'先定位篇名与章节，再用反复句的差异检查次序、缺句及异体字。仍按原先格式输出。',
    'RIDDLE':'先判断题型，检查谜面的每条限制和谜底是否一致，优先常用本名或固定说法。仍只输出谜底。'}
CAP={'CODE':256,'CAST':32,'RIDDLE':48,'PROGRAM':512,'GRID':256,'POEM':512}
def ask(z,t,arm):
    kind=t['task']
    p=t['prompt']+ADD[kind]
    if arm=='guide':p=GUIDE[kind]+'\n'+p
    budget=320 if arm=='think'else 0
    contents=[]
    if kind=='CAST':
        b=z.read('images/'+t['im']+'.png');assert digest(b)==t['im']
        uri='data:image/png;base64,'+base64.b64encode(b).decode()
        contents.append(dict(type='image_url',image_url=dict(url=uri)))
    contents.append(dict(type='text',text=p))
    seed=7658
    data=dict(model='qwen4-35b-a3b',messages=[dict(role='user',content=contents)],temperature=0.,seed=seed,max_tokens=CAP[kind]+budget,
            reasoning={'exclude':True},thinking_budget=budget,chat_template_kwargs=dict(enable_thinking=budget>0))
    req=urllib.request.Request('http://127.0.0.1:18080/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    r=dict(id=t['id'],task=kind,arm=arm,cap=CAP[kind]+budget,budget=budget,prompt_sha=digest(p.encode()),im=t['im'])
    start=time.monotonic()
    try:
        with api.open(req,timeout=120)as f:ret=json.load(f)
        c=ret['choices'][0];u=ret['usage']
        r.update(answer=(c['message'].get('content')or '').strip(),tokens=u['completion_tokens'],finish=c['finish_reason'],
                 reported_thinking=(u.get('completion_tokens_details')or {}).get('reasoning_tokens'))
    except Exception as e:r['error']=type(e).__name__
    r['ms']=round(1000*(time.monotonic()-start),1)
    return r
def main():
    assert __debug__ and str(D)=='/tmp/lmfs-v6-zhw-1224/final7'
    os.umask(0o077)
    lock=(D.parent/'teacher.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    healthy()
    path=D/'aux_prompts.json'
    assert digest(path.read_bytes())=='9dc4c08a0e2bb2202dd862d72e45c572a9f140f41813c53ea71ebf945431b26e'
    items=json.loads(path.read_bytes())
    assert len(items)==379 and all(set(t)=={'id','task','im','prompt'}and bool(t['im'])==(t['task']=='CAST')for t in items)
    img=D.parent/'v71/teacher_inputs.zip'
    assert digest(img.read_bytes())=='e8303536ab707fac9ac9972e5af653c970db099c8170be78d2059fa0ccbc4a17'
    z=zipfile.ZipFile(img);out=D/'aux_predictions.jsonl'
    errors=0
    modes=['plain','guide','think'];seen=set()
    if out.exists():
        for x in map(json.loads,out.read_bytes().splitlines()):seen.add((x['id'],x['arm']))
    with out.open('a')as f:
        for i,t in enumerate(items):
            k=i%3
            for mode in modes[k:]+modes[:k]:
                if (t['id'],mode)in seen:continue
                if now()>=datetime(2026,12,25,11,30,tzinfo=Z)or(D/'stop').exists():raise SystemExit(4)
                rec=ask(z,t,mode)
                print(json.dumps(rec,ensure_ascii=False),file=f,flush=True)
                errors=errors+1 if 'error'in rec else 0
                if errors>=3:raise RuntimeError('teacher unavailable')
            if i%10==9:print(now(),'done',i+1,flush=True)
    healthy();print(now(),digest(out.read_bytes()),flush=True)
if __name__=='__main__':main()
