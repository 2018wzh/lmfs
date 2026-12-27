import asyncio,json,secrets,time,os,math
from practice import pk,checks
from websockets.asyncio.server import serve
from websockets.asyncio.client import connect
from PIL import Image,ImageDraw
from pathlib import Path
def cards():
 out=[]
 for i,k in enumerate(pk.PLAN):
  j=i%2
  im=Image.new('RGB',(336,336),['red','blue'][j])
  if k=='cast':ImageDraw.Draw(im).text((55,130),'AB'[j],font_size=96)
  p,r,h={
  'arc':('训练输入 [[1,2],[3,4]] 输出 [[1,2],[3,4]] 测试输入 '+['[[1,2]]','[[2,1]]'][j],['[[1,2]]','[[2,1]]'][j],''),
  'picture':('图中是什么颜色？',['红色','蓝色'][j],'红色或蓝色'),
  'poem':(['床前明月光，_____。','春眠不觉晓，_____。'][j],['疑是地上霜','处处闻啼鸟'][j],['静夜思：床前明月光，_____。','春晓：春眠不觉晓，_____。'][j]),
  'riddle':(['有面没有口，有脚没有手，虽有四只脚，自己不会走。打一家具','白天出现晚上消失，给大地带来光和热。打一星体'][j],['桌子','太阳'][j],''),
  'math':(f'计算 {3+j}+5',str(8+j),'A. 8 B. 9 C. 10 D. 11'),
  'code':(f'请实现 Python 函数，返回整数 x 加 {j+1} 的和。\ndef f(x):',f'assert f(3)=={4+j}\nassert f(-1)=={j}',''),
  'cast':('识别图中英文字母\n候选名单：A、B、C、D、E、F、G、H、I','AB'[j],''),
  'object':('猜一个常见水果，'+['红色，圆形','黄色，弯曲'][j],['苹果','香蕉'][j],'')}[k]
  out.append(pk.Card(kind=k,prompt=p,reference=r,hint=h,image=pk.encode(im) if k in ('arc','cast','picture') else ''))
 from contracts.prompt_protocol import parse_cast_candidates,build_code_prompt,build_poem_prompt
 for c in out:
  if c.kind=='cast':assert len(parse_cast_candidates(c.prompt))==9
  if c.kind=='code':build_code_prompt(c.prompt)
  if c.kind=='poem':build_poem_prompt(c.prompt)
 pk.prepare(out)
 return out
async def baseline(port,m):
 async with connect(f'ws://127.0.0.1:{port}/baseline',subprotocols=['lmfs.v1'],proxy=None) as w:
  async for raw in w:
   s=json.loads(raw);p=s['phase'];k=s['kind'];v=None
   if p=='preview':a='received'
   elif p=='buzz':
    prob={'arc':.46,'picture':.85,'poem':.95,'riddle':.68,'math':.72,'code':.92,'cast':.70,'object':1}[k]
    if prob < (0,.68,.82)[m]:continue
    delay=(.002,.018,.030)[m]
    try:
     raw=await asyncio.wait_for(w.recv(),delay)
     s=json.loads(raw)
     assert s['phase']=='answer' and s['active']=='A'
     continue
    except TimeoutError:a='buzz'
   elif p=='answer' and s['active']=='B':
    await asyncio.sleep(.25)
    if k=='cast' and 'B' not in s['picked']:a='pick';v=next(x for x in range(1,10) if x not in s['tiles'])
    else:
     a='answer';v={'math':('A' if s['hint'] else '8'),'code':'def f(x): return x+1','arc':'[[1,2]]','picture':'红色','poem':'疑是地上霜','riddle':'桌子','cast':'A','object':'苹果' if '红' in s['prompt'] else '香蕉'}[k]
   else:continue
   await w.send(json.dumps(dict(rev=s['rev'],action=a,value=v)))
async def grade(g):
 k=g.card.kind;r=g.card.reference;v=g.pending['text'].strip().replace(' ','').strip('。')
 if k=='code':
  z=await checks.run(g.pending['text'],r)
  print('checks',z['status'])
  ok=z.get('status')=='done' and all(x['passed'] for x in z['cases'])
 elif k=='math' and g.active in g.hints:ok=v=='AB'[int(r)-8]
 else:ok=v==r
 if g.pending['type']=='ask':
  return 'yes' if r in v or any(x in v for x in ('水果','食物','植物','可以吃','能吃',('红' if r=='苹果' else '黄'))) else 'no' if any(x in v for x in ('苹果','香蕉','动物','工具','家具')) else 'inappropriate'
 return 'correct' if ok else 'wrong'
async def main():
 q=asyncio.Queue();keys=set();codes=set()
 async def handler(w):
  assert w.subprotocol=='lmfs.v1' and w.remote_address[0]=='127.0.0.1'
  t='B' if w.request.path=='/baseline' else 'A'
  if t=='A':
   key=json.loads(await w.recv())['resume'];assert key not in keys;keys.add(key)
   code=secrets.token_hex(4);assert code not in codes;codes.add(code)
   await w.send(json.dumps(dict(code=code)))
  await q.put((t,w));await w.wait_closed()
 async with serve(handler,'127.0.0.1',0,subprotocols=['lmfs.v1'],compression=None) as server:
  port=server.sockets[0].getsockname()[1]
  a=await asyncio.create_subprocess_exec('bash','./start_v10_agent.sh',env=dict(os.environ,JUDGE_IP="127.0.0.1",JUDGE_PORT=str(port),PYTHONPATH=os.path.abspath("w82/valid/observe")))
  print('agent',a.pid,port)
  try:
   for m in range(3):
    g=pk.Game(pk.Setup(cards=cards(),preview_seconds=5))
    b=asyncio.create_task(baseline(port,m))
    for _ in range(2):
     t,w=await asyncio.wait_for(q.get(),45);g.online[t]=w
    assert len(g.online)==2 and not any(g.score.values()) and not any(g.used.values())
    print('start',m,len(keys),len(codes),time.time())
    async def read(t,w):
     async for raw in w:
      msg=json.loads(raw);act=msg['action'];g.tick()
      if msg['rev']!=g.rev or g.released[t]!=g.rev:
       print('stale',t,act);await w.send('{"error":"stale"}');continue
      if act=='received' and g.phase=='preview':g.acknowledge(t);continue
      try:g.play(t,act,msg.get('value'))
      except ValueError as e:print('illegal',t,act,e);await w.send(json.dumps(dict(error=str(e))));continue
      if g.phase=='judge':
       verdict=await grade(g);print(g.number,t,act,verdict);g.judge(verdict)
     assert g.phase=='finished'
    readers=[asyncio.create_task(read(t,w)) for t,w in g.online.items()]
    g.judge('start')
    await asyncio.wait_for(pk.dispatch(g),600)
    for w in g.online.values():await w.close()
    await asyncio.gather(*readers,b)
    ev=g.events;g.audit["origin"]=g.origin
    buzz=[round(g.audit['states'][i]['ms']-g.audit['states'][i-1]['ms'],3) for i,e in enumerate(ev) if e['action']=='buzz' and e['team']=='A']
    print('END',m,g.phase,g.number,g.score,g.used,buzz,[e['action'] for e in ev if e['action'] in ('timeout','sync_error','no_buzz')],time.time())
    Path(f'w82/valid/game{m}.json').write_text(json.dumps([ev,g.audit]))
    assert g.phase=='finished' and g.number==16
  finally:
   if a.returncode is None:a.terminate()
   await a.wait()
if __name__=='__main__':asyncio.run(main())