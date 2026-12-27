from api import call
from cases import *
import time,concurrent.futures as cf,sys
name=sys.argv[1]
def one(x):
    for attempt in range(9):
        try:
            time.sleep(.55); start=time.perf_counter()
            r=call(name,x['txt'],x['img'],x['n'])
            dt=time.perf_counter()-start
            r.raise_for_status()
            j=r.json()
            a=j['choices'][0]
            return dict(id=x['id'],kind=x['kind'],model=j['model'],answer=(a['message']['content'] or '').strip(),tokens=j['usage']['completion_tokens'],usage=j['usage'],seconds=dt,batch=1,finish=a['finish_reason'],tiles=x['tiles'])
        except Exception as e:
            print(x['id'],type(e).__name__,getattr(getattr(e,'response',None),'status_code',None),flush=True)
            time.sleep(min(45,2**attempt)+random.random())
    return None
items=pending(name)
random.Random(42).shuffle(items)
with cf.ThreadPoolExecutor(3) as ex,open(name+'.jsonl','a',encoding='utf8') as f:
    for job in cf.as_completed([ex.submit(one,x) for x in items]):
        row=job.result()
        if row:print(json.dumps(row,ensure_ascii=False),file=f,flush=True)


