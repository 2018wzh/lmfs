import httpx,asyncio,os,time,re
async def main():
 async with httpx.AsyncClient(base_url='http://127.0.0.1:28635',trust_env=False,timeout=30) as c:
  async def counts():
   s=(await c.get('/metrics')).raise_for_status().text
   def val(k):
    a=re.findall(r'^vllm:num_requests_'+k+r'(?:\{[^\n]*\})? ([\d.]+)',s,re.M)
    assert a,k
    return sum(map(float,a))
   return val('running'),val('waiting')
  async def drain():
   for _ in range(100):
    if await counts()==(0,0):return
    await asyncio.sleep(.1)
   raise RuntimeError('busy')
  await drain()
  for n in (1,2,4):
   async def request():
    r=await c.send(c.build_request('POST','/v1/completions',json=dict(model=os.path.abspath('base_mb'),prompt='Count upwards: 1 2 3',stream=True,max_tokens=1024,ignore_eos=True)),stream=True)
    r.raise_for_status()
    async for l in r.aiter_lines():
     if l.startswith('data:'):return r
    raise RuntimeError
   streams=await asyncio.gather(*(request() for i in range(n)))
   active=await counts()
   print('active',active)
   assert active==(n,0)
   t=time.monotonic()
   await asyncio.gather(*(r.aclose() for r in streams))
   await drain()
   print('drain_ms',round(1000*(time.monotonic()-t)))
   replies=await asyncio.gather(*(c.post('/v1/completions',json=dict(model=os.path.abspath('base_mb'),prompt='Hello',max_tokens=8)) for i in range(4)))
   assert all(r.status_code==200 and r.json()['choices'] for r in replies)
   await drain()
   print('reuse 4 ok')
asyncio.run(main())
