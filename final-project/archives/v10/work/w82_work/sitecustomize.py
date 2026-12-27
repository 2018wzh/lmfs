import httpx,time
send=httpx.AsyncClient.send
async def observed(self,request,*args,**kwargs):
    if request.method=="POST":
        stamp=time.monotonic()
        with open("/ai/lmfs2026/gjzwzh/v8/w82/posts","a") as f:
            print(stamp,request.url.path,file=f)
    return await send(self,request,*args,**kwargs)
httpx.AsyncClient.send=observed
