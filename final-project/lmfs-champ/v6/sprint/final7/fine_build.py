"""Neutral and high-resolution views share one preselected student call and exactly the same prompt."""
from pathlib import Path
import hashlib
D=Path(__file__).resolve().parent
s=(D/'probe83.py').read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='777e6831529a7ea26b638175eef174f0a6c4ba879ed95ca9de77a30a153517f7'
s=s.replace("'z7native3'","'z7native3','z7native4','z7retain'")
s=s[:s.index("    with zipfile.ZipFile(Z/'early.zip')")]+'''    assert w.sha(Z/'fine.zip')=='a3ededae5c3f9acae8cef4428597b53f33d202729790a609d4f9aed2e9abf49b'
    with zipfile.ZipFile(Z/'fine.zip')as z:
        items=[(t['id'],t['prompt'],z.read(t['image']))for t in json.loads(z.read('items.json'))]
    assert len(items)==108
    import io,re,dataclasses
    from PIL import Image
    def summary(msg,resp):
        value,state,steps,answer=nt.parse(tok,resp)
        return dict(status=state,value=math_guard.strict_numeric(value or ''),thinking=steps,answer_tokens=answer,
           query=nt.digest(msg.prompt),detail=nt.digest(msg.image[1]),finish=resp.finish_reason)
'''+s[s.index('    async with vl.Server'):]
s=s[:s.index('            async def one(idx,t):')]+'''            async def one(idx,t):
                uid,p,public=t
                assert sha(public)[:24]==uid
                im=Image.open(io.BytesIO(public)).convert('RGB')
                small=im.resize((336,252),Image.Resampling.LANCZOS)
                buf=io.BytesIO();small.save(buf,format='PNG')
                overview=buf.getvalue()
                pref=nt.native_user(tok,nt.task_prompt(p,'math',True),True)
                first=GenerationRequest(pref,image=overview,max_tokens=cap,stop=('</zoom>',),native=True)
                answer=await asyncio.wait_for(eng.generate(first),12)
                match=re.fullmatch(r'([^<>]{0,200})<zoom>([A-IX])</zoom>\\s*',answer.text)
                record=dict(id=uid,action=None,viewed=False,first_cost=len(answer.token_ids),overview_sha=sha(overview))
                if not match or answer.finish_reason!='stop' or nt.CLOSE in answer.token_ids:return record
                action=match[2];record['action']=action
                if action=='X' or len(answer.token_ids)+8>=cap:return record
                assert answer.text.rstrip() in tok.decode(answer.token_ids,skip_special_tokens=False)
                prompt=pref+answer.text+'\\n'+nt.VISION+'\\n'
                assert prompt.count('<think>')==1 and '</think>'not in prompt and prompt.count(nt.VISION)==2
                high,rect=nt.zoom(public,action)
                # A resolution-degraded copy of the very same region, downsampled via the overview.
                blurry=small.resize(im.size,Image.Resampling.BILINEAR).crop(rect)
                blurry=blurry.resize(Image.open(io.BytesIO(high)).size,Image.Resampling.LANCZOS)
                b=io.BytesIO();blurry.save(b,format='PNG')
                data=[('low',b.getvalue()),('high',high)]
                if idx%2:data.reverse()
                for method,raw in data:
                    req=GenerationRequest(prompt,image=(overview,raw),max_tokens=cap-len(answer.token_ids),native=True)
                    reply=await asyncio.wait_for(eng.generate(req),12)
                    record[method]=summary(req,reply)
                assert record['low']['query']==record['high']['query']
                record.update(viewed=True,box=rect,distinct=record['low']['detail']!=record['high']['detail'])
                return record
            with (out/'fine.jsonl').open('x')as f:
                for i in range(0,len(items),4):
                    gate()
                    for r in await asyncio.gather(*(one(j,items[j])for j in range(i,i+4))):print(json.dumps(r),file=f,flush=True)
                    if i%12==8:print(now(),'done',i+4,flush=True)
    (out/'finish.json').write_text(json.dumps(dict(weight=expected,sha=w.sha(out/'fine.jsonl'),n=len(items))))
    print(now(),'done',flush=True)
'''+s[s.index("if __name__=='__main__':"):]
compile(s,'fine_probe.py','exec')
(D/'fine_probe.py').write_bytes(s.encode())
print(hashlib.sha256(s.encode()).hexdigest())
