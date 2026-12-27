import asyncio,json,hashlib,io,base64,os,time
from pathlib import Path
from collections import Counter
from PIL import Image
from contracts import prompt_protocol as pp
from harness import pk_server,solvers,trace_log
from harness.sandbox import SandboxPool
from harness.v10_game_policy import object_action
from connect_agent import parse_args
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
manifest=Path('contracts/split_manifest.json').read_bytes()
assert hashlib.sha256(manifest).hexdigest()=='166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
m=json.loads(manifest);splits=m['splits'];dev=set(splits['dev'])
assert len(dev)==28 and '01' in dev and not dev.intersection(splits['calib']+splits['locked_holdout'])
raw=Path('../w82/banks/01/cards.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==m['bank_sha256']['01']
cards=json.loads(raw)
assert Counter(c['kind'] for c in cards)==dict.fromkeys(pp.VALID_KINDS,2)
def mask(q,image):
 first=int.from_bytes(hashlib.sha256(q.encode()).digest(),'big')%9+1
 tiles=[first,5 if first!=5 else 2]
 im=Image.open(io.BytesIO(base64.b64decode(image.split(',',1)[1])))
 w,h=im.size;out=Image.new('RGB',im.size,pp.CAST_MASK_HEX)
 for k in tiles:
  r,c=divmod(k-1,3)
  box=(c*w//3,r*h//3,(c+1)*w//3,(r+1)*h//3)
  out.paste(im.crop(box),box)
 buf=io.BytesIO();out.save(buf,'PNG')
 return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode(),tiles
async def main():
 args=parse_args(['--judge-ip','127.0.0.1'])
 assert args.model==os.path.abspath('../base_mb')
 seen=set();errors=timeouts=empty=0
 async with pk_server.create_backend(args.model,28635) as backend:
  sent=[];bad=[]
  async def request(req):
   assert req.url.host=='127.0.0.1' and req.url.port==28635
   sent.append(json.loads(req.content)['model'])
  async def response(res):
   if res.status_code!=200:bad.append(res.status_code)
  backend.client.event_hooks={'request':[request],'response':[response]}
  with SandboxPool(max_workers=2) as pool:
   registry=pk_server.MatchSessionHandler(backend,sandbox=pool).solvers
   for i,c in enumerate(cards,1):
    k=c['kind']
    if k in seen:continue
    seen.add(k);sent.clear()
    q=f'bank-01-{i:02d}';img=c['image'] or None;tiles=[]
    if k=='cast':img,tiles=mask(q,img)
    state=dict(id=q,kind=k,remaining=30 if k=='code' else 10,prompt=c['prompt'],image=img,hint='',events=[],tiles=tiles,team='A',active='A')
    s=solvers.create_session_for_question(state,backend,sandbox=pool,solvers=registry)
    s.own_answer_turn=True
    sink,key=trace_log.begin_local()
    start=time.monotonic();answer='';src=''
    try:
     if k=='object':
      state.update(number=15,turn=1,phase='answer',rev=1)
      action=await asyncio.wait_for(object_action(s,state),9.7)
      if action:src,answer=action
     else:
      first=await asyncio.wait_for(s.solver.fast(s),s.safe_remaining_ms()/1000 if k in ('code','arc','math') else 6)
      s.record_candidate(first)
      if s.safe_remaining_ms()>50 and s.solver.can_verify(s,first):
       v=await asyncio.wait_for(s.solver.verify(s),s.safe_remaining_ms()/1000)
       s.record_candidate(v,protect_valid=True)
      best=s.best_candidate()
      if best:src=best.source
      answer=solvers.code_submission(best) if k=='code' else best.answer if best and best.valid else ''
     expected={'cast':'cast-v8','picture':'pic3','riddle':'pic3'}.get(k,args.model)
     assert set(sent)=={expected},(k,sent)
    except asyncio.TimeoutError:timeouts+=1
    except Exception:
     import traceback
     traceback.print_exc();errors+=1
    finally:
     await s.cancel_all();s.purge()
     events=trace_log.finish_local(sink,key)
    empty+=int(not answer.strip())
    print(q,k,src,len(answer),len(sent),set(sent),round(time.monotonic()-start,2),flush=True)
 print(dict(bank='01',questions=len(seen),calib_requests=0,locked_holdout_requests=0,errors=errors,timeouts=timeouts,empty=empty,http_errors=bad))
 assert len(seen)==8 and not (errors or timeouts or empty or bad)
if __name__=='__main__':asyncio.run(main())
