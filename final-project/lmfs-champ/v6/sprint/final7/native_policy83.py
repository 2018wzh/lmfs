"""Match native tool supervision. A complete free model call comes before the second image."""
from native_runtime import create
from make_runner import D,replace,build
def active():
    f=create()
    p='harness/native_turn.py'
    replace(f,p,"if 'structured_outputs'not in args:args['stop']=list(EOS)", """if 'structured_outputs'not in args:
        stops=args.get('stop') or []
        if '</zoom>' in stops:args['include_stop_str_in_output']=True
        args['stop']=list(dict.fromkeys([*stops,*EOS]))""")
    replace(f,p,'    limit:int=0','''    limit:int=0
    first_tokens:int=0
    policy:str='plain'
    after_view:bool=False''')
    replace(f,p,'async def examine(session,kind,view,deadline,cap=192,force_action=None):','async def examine(session,kind,view,deadline,cap=192,policy="free"):')
    original=f[p].decode()
    a=original.index('            # A constrained action')
    b=original.index("        if rem()<.16 or not active()",a)
    patch='''            if policy not in ('free','pick','optional'):raise ValueError('unknown action policy')
            r.policy=policy
            if policy=='free':
                first=prompt
                req=GenerationRequest(first,image=image,max_tokens=cap,stop=('</zoom>',),native=True)
            else:
                first=prompt+'<zoom>'
                req=GenerationRequest(first,image=image,max_tokens=1,regex='[A-IX]'if policy=='optional'else'[A-I]',native=True)
            r.preview=req.request_id
            result=await send(req)
            if not active():return finish('obsolete')
            if result is None:return finish('missing_action')
            r.first_tokens=len(result.token_ids)
            emitted=(result.text or '')
            if policy=='free':
                if '<zoom>'not in emitted:
                    answer,status,r.thought_tokens,r.answer_tokens=parse(tok,result)
                    return finish(status,answer)
                m=re.fullmatch(r'([^<>]{0,200})<zoom>([A-IX])</zoom>\\s*',emitted)
                if not m or result.finish_reason!='stop' or CLOSE in result.token_ids:return finish('invalid_action')
                action=m[2]
                decoded=tok.decode(list(result.token_ids),skip_special_tokens=False)
                if emitted.rstrip() not in decoded:return finish('unverified_action')
                # Native completion resumes by appending the visual observation to the assistant's exact emitted prefix.
                prompt=first+emitted+'\\n'+(VISION+'\\n' if action!='X' else '')
            else:
                action=emitted.strip()
                if len(action)!=1 or action not in SITES+'X':return finish('no_action')
                if len(result.token_ids)!=1 or tok.decode(result.token_ids,skip_special_tokens=True).strip()!=action:return finish('unverified_action')
                prompt=follow(first,action)
            r.action=action
            if rem()<.25 or r.first_tokens+8>=cap:return finish('no_time')
            if action!='X':
                enlarged,box_used=await asyncio.wait_for(asyncio.to_thread(zoom,image,action),timeout=min(.3,max(.03,rem()-.15)))
                if not active():return finish('obsolete')
                use=(image,enlarged);r.view_box=box_used;r.view_sha=digest(enlarged)
            trace_log.emit('native_action',request=r.preview,region=action,policy=policy,
                first_prompt_sha=digest(first),action_sha=digest(emitted),prefix_preserved=prompt.startswith(first+emitted),
                images=2 if isinstance(use,tuple) else 1)
'''
    f[p]=(original[:a]+patch+original[b:]).encode()
    replace(f,p,'req=GenerationRequest(prompt,image=use,max_tokens=cap,native=True)','req=GenerationRequest(prompt,image=use,max_tokens=cap-r.first_tokens,native=True)')
    replace(f,p,'continued=bool(r.preview),limit=cap)','continued=bool(r.preview),limit=cap-r.first_tokens)')
    replace(f,p,'        return finish(status,answer)\n    except asyncio.CancelledError:',"""        r.after_view=bool(r.forwarded and status=='closed' and r.thought_tokens>0 and answer)
        return finish(status,answer)
    except asyncio.CancelledError:""")
    return f
if __name__=='__main__':build('active83',active())
