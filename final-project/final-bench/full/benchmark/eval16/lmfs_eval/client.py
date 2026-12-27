"""Thin transport for the unmodified examples.model_client.ModelClient."""
import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import time
import httpx

ECNU='https://chat.ecnu.edu.cn/open/api/v1/'
DEFAULT_LOCAL='http://127.0.0.1:8001/v1/'

class RequestFailure(Exception):
    pass

def endpoint(args):
    if args.provider=='ecnu':
        if args.url:
            raise ValueError("校内模式固定使用 ChatECNU 地址，其他服务请选 local")
        return ECNU, 'ECNU_API_KEY'
    url=httpx.URL(args.url or DEFAULT_LOCAL)
    if (url.scheme not in ('http','https') or url.host not in ('127.0.0.1','localhost','::1')
            or url.query or url.fragment or url.userinfo):
        raise ValueError("local 只连接本机服务，远端模型请先做 SSH 本地端口转发")
    return str(url).rstrip('/')+'/', 'VLLM_API_KEY'


def scrub(data,key):
    # Even if a custom service echoes the bearer value, do not persist it.
    if not key:
        return data
    if isinstance(data,str):
        return data.replace(key,'[redacted]').encode('utf-8','replace').decode('utf-8')
    if isinstance(data,list):
        return [scrub(v,key) for v in data]
    if isinstance(data,dict):
        return {k:scrub(v,key) for k,v in data.items()}
    return data


class Transport:
    def __init__(self,args,out,transport=None):
        self.args,self.out=args,out
        url,env=endpoint(args)
        self.key=os.getenv(env,'')
        if args.live and args.provider=='ecnu' and not self.key.strip():
            raise ValueError("缺少 ECNU_API_KEY，未发送任何请求")
        self.client=httpx.AsyncClient(base_url=url,headers={'Authorization':'Bearer '+(self.key or 'EMPTY')},
            trust_env=False,timeout=args.ceiling,transport=transport,follow_redirects=False)
        self.total=0
        self.calls=[]
        self.phase='answer'
        self.lock=asyncio.Lock()
        self.fatal=None

    async def post(self,path,*,json):
        if path!='chat/completions' or not self.args.live:
            raise RequestFailure('disabled')
        payload=dict(json)
        if self.args.thinking:
            payload['thinking']={'type':'enabled'}
        if self.args.temperature is not None:
            payload['temperature']=self.args.temperature
        if self.args.max_tokens is not None:
            payload['max_tokens']=min(self.args.max_tokens,payload['max_tokens'])
        async with self.lock:
            if self.fatal or self.total>=self.args.max_requests:
                self.fatal=self.fatal or 'request_cap'
                raise RequestFailure(self.fatal)
            self.total+=1
            record={'request':self.total,'phase':self.phase,'input':self.archive(payload)}
            self.calls.append(record)
            start=time.monotonic()
            try:
                response=await self.client.post(path,json=payload)
                record['http']=response.status_code
                if response.status_code!=200:
                    failure='HTTP_'+str(response.status_code)
                    if response.status_code in (400,401,402,403,404,413,422,429):
                        self.fatal=failure
                    raise RequestFailure(failure)
                data=response.json()
                choice=data['choices'][0]
                message=choice['message']['content']
                if not isinstance(message,str) or not message.strip():
                    raise RequestFailure("empty_response")
                message.encode('utf-8')
                record.update(output=message,model_returned=data.get('model'),
                              finish_reason=choice.get('finish_reason'),
                              usage={k:v for k,v in (data.get('usage') or {}).items()
                                  if k in ('prompt_tokens','completion_tokens','total_tokens') and type(v) is int})
                return response
            except asyncio.CancelledError:
                record['error']='cancelled'
                raise
            except RequestFailure as e:
                record['error']=str(e)
                raise
            except (httpx.HTTPError,ValueError,TypeError,KeyError,IndexError,AttributeError) as e:
                record['error']=type(e).__name__
                raise RequestFailure(record['error']) from None
            finally:
                record['seconds']=time.monotonic()-start

    def archive(self,payload):
        def freeze(x):
            if isinstance(x,dict):
                return {k:freeze(v) for k,v in x.items()}
            if isinstance(x,list):
                return [freeze(i) for i in x]
            if isinstance(x,str) and x.startswith('data:image/') and ';base64,' in x:
                data=base64.b64decode(x.split(',',1)[1],validate=True)
                fname='images/'+hashlib.sha256(data).hexdigest()+'.png'
                folder=self.out/'images'
                folder.mkdir(exist_ok=True)
                if not (self.out/fname).exists():
                    (self.out/fname).write_bytes(data)
                return fname
            return x
        return freeze(payload)
