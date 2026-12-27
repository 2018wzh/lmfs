from api import call
from cases import cases
import concurrent.futures as cf
import json, pathlib, random, time
import sys
name=sys.argv[1]
path=pathlib.Path(name+'-arc-constrained.jsonl')
done={json.loads(l)['id'] for l in path.read_text(encoding='utf8').splitlines()} if path.exists() else set()
items=[t for t,c in cases() if t['kind']=='arc' and t['id'] not in done]
def run(t):
    prompt=t['txt']+'\n最终答案必须是一个合法的 JSON 二维数字数组。直接输出数组，第一字符为 [，最后一个字符为 ]。不要分析、解释、Markdown、代码围栏或其他文字。\nReturn only the final JSON 2D array, no explanation or markdown.'
    for attempt in range(7):
        try:
            time.sleep(.55)
            start=time.perf_counter()
            response=call(name,prompt,None,1536)
            elapsed=time.perf_counter()-start
            response.raise_for_status()
            j=response.json()
            choice=j['choices'][0]
            return dict(id=t['id'],kind='arc',model=j['model'],answer=(choice['message']['content'] or '').strip(),tokens=j['usage']['completion_tokens'],usage=j['usage'],seconds=elapsed,batch=1,finish=choice['finish_reason'],tiles=[])
        except Exception as exc:
            print(t['id'],type(exc).__name__,getattr(getattr(exc,'response',None),'status_code',None),flush=True)
            time.sleep(min(45,2**attempt)+random.random())
    return None
with cf.ThreadPoolExecutor(3) as pool,path.open('a',encoding='utf8') as f:
    for future in cf.as_completed([pool.submit(run,t) for t in items]):
        r=future.result()
        if r:print(json.dumps(r,ensure_ascii=False),file=f,flush=True)

