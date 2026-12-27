from pathlib import Path
from hashlib import sha256
D=Path(__file__).resolve().parent
source=(D/'branch_probe.py').read_bytes()
assert sha256(source).hexdigest()=='2290525973225ed9a05e63f949ea8a92f5f473f618c6f94a434cc643dd58b0ec'
source=source.decode().split('async def main(')[0].replace("'z7lang','z7vis'","'z7lang','z7vis','z7native','z7native2','z7native3'")
a=(D/'pilot82.py').read_text()
a=source+'\nimport collections\n'+a[a.index('class Session:'):]
a=a.replace('native82.zip','active83.zip').replace('9ce50f96a4ac8ad20242777cc7976dbcf732a54ecca92d7a45deb834a35eca7c','fe99ed57af89df318c8d4f480d58ed526751a93f975b69af744bbd26c92510a6')
a=a.replace('    async with vl.Server','''    assert w.sha(Z/'native_audit.zip')=='eec0d690f003d14f0b63efc26995c889e60e43de5e0a4dacad55b8498bedbede'
    with zipfile.ZipFile(Z/'native_audit.zip')as z:
        audit=[(v['id'],v['prompt'],z.read(v['image']))for v in json.loads(z.read('items.json'))]
    assert len(audit)==45
    items=audit+items
    async with vl.Server''')
a=a.replace('cap=384','cap=192')
start=a.index('                assert sha(img)')
end=a.index('                return out',start)
a=a[:start]+'''                assert sha(img)[:24]==uid.removeprefix('n82_')
                out=[]
                choices=['raw','chat_off','plain','free']
                if os.getenv('PICK83')=='1':choices=['pick','free']
                k=idx%len(choices)
                for mode in choices[k:]+choices[:k]:
                    s=Session(eng,p,img)
                    log,key=trace_log.begin_local()
                    try:
                        if mode in ('raw','chat_off'):
                            prompt=('[MATH]\\\\n'+p+'\\\\n'+pp.ANSWER_TRIGGER) if mode=='raw' else nt.native_user(tok,nt.task_prompt(p,'math',False),True,False)
                            req=GenerationRequest(prompt,image=img,max_tokens=32 if mode=='raw'else cap,native=mode=='chat_off')
                            reply=await asyncio.wait_for(eng.generate(req),timeout=12)
                            result=nt.Observation('direct'if reply.finish_reason=='stop'else 'limit',answer=reply.text if reply.finish_reason=='stop'else None,
                                answer_tokens=len(reply.token_ids),milliseconds=round(reply.elapsed_ms,2),limit=req.max_tokens)
                        else:
                            result=await nt.examine(s,'math',mode!='plain',time.monotonic()+10,cap,policy=mode if mode=='pick'else'free')
                    finally:ev=trace_log.finish_local(log,key)
                    v=math_guard.strict_numeric(result.answer or '')
                    r=dict(id=uid,view=mode in ('free','pick'),method=mode,answer=v,**result.measurements(),
                        first_active=any(t['event']=='native_action'and t['fields']['prefix_preserved']for t in ev['events']),
                        resumed=any(t['event']=='native_resume'and t['fields'].get('image_count')==2 and t['fields']['continued']and t['fields']['template_open']for t in ev['events']))
                    out.append(r)
'''+a[end:]
a=a.replace("print(now(),i+4,totals,flush=True)","print(now(),min(len(items),i+4),totals,flush=True)")
compile(a,'probe83.py','exec')
(D/'probe83.py').write_bytes(a.encode())
print(sha256(a.encode()).hexdigest())
