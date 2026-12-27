"""Training-side probe of the packaged chat template. No private model traces or grading data leave the host."""
from pathlib import Path
import asyncio,sys,os,hashlib,dataclasses,time,json,zipfile,subprocess,collections
from branch_probe import D,Z,w,prepare,now,gate,sha
assert __debug__ and not w.LOCAL
async def run(g,tag,label,n):
    assert g in (4,5) and tag in ('mb','vh71') and n in (4,8,16,32)
    q,memo,out,model,lease,expected=prepare(g,tag,label)
    sys.path.insert(0,str(out/'runner'))
    from serving import launch_vllm as vl
    from serving.shared_profile import configure
    from serving.backend import VLLMBackend,GenerationRequest,_image_uri
    from contracts import prompt_protocol as pp
    from transformers import AutoTokenizer
    total=int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True))
    base=vl.command
    def sized(*a,**kw):
        argv,profile=configure(base(*a,**kw),total)
        argv[argv.index('--limit-mm-per-prompt')+1]='{"image":2,"video":0}'
        (out/'profile.json').write_text(json.dumps(profile));return argv
    vl.command=sized
    os.environ.update(LMFS_SHARED='1',LMFS_MAX_ACTIVE='4')
    loc=str(model/'model')
    tok=AutoTokenizer.from_pretrained(loc,local_files_only=True,trust_remote_code=False)
    assert tok.convert_tokens_to_ids('</think>')==248069 and tok.convert_tokens_to_ids('<think>')==248068
    template=(model/'model/chat_template.jinja').read_text()
    assert sha(template.encode())=='a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715'
    assert tok.chat_template==template
    marker='<|vision_start|><|image_pad|><|vision_end|>'
    class Native(VLLMBackend):
        def _body(self,prompt,image,**kwargs):
            if not isinstance(prompt,str) or not prompt.startswith('<|im_start|>'):return super()._body(prompt,image,**kwargs)
            kw={'model':self.model,'temperature':0,'add_special_tokens':False,**kwargs}
            kw['stop']=['<|im_end|>','<|endoftext|>']
            if not image:return '/v1/completions',kw|dict(prompt=prompt)
            left,right=prompt.split(marker)
            content=[dict(type='text',text=left),dict(type='image_url',image_url=dict(url=_image_uri(image))),dict(type='text',text=right)]
            return '/v1/chat/completions',kw|dict(messages=[dict(role='user',content=content)],add_generation_prompt=False)
    def format_user(p,im,on):
        content=([dict(type='image')]if im else[])+[dict(type='text',text=('\n'if im else '')+p)]
        prompt=tok.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True,enable_thinking=on)
        assert prompt.endswith('<|im_start|>assistant\n<think>\n'+(''if on else '\n</think>\n\n'))
        assert prompt.count(marker)==int(bool(im))
        return prompt
    port=18941+g
    assert w.idle(g)
    print(now(),'native pilot',label,expected,flush=True)
    with zipfile.ZipFile(Z/'early.zip')as z:
        art=json.loads(z.read('items.json'))
        tests=[(t['id'],t['prompt'],z.read(t['image'])) for t in art[:n]]
    tests.extend([(t['id'],t['prompt'],memo[t['image']])for t in q[:n]])
    tests.extend([('toy_'+str(i),f'Compute {i} + {i+7}. Return just the numeric answer.',None)for i in range(1,n+1)])
    async with vl.Server(port,out/'vllm.log',loc,8192):
        async with Native(loc,port,tokenizer=tok)as eng:
            await eng.warmup(['[MATH]\n'+str(i)+'+3=?\n'+pp.ANSWER_TRIGGER for i in range(1,5)])
            async def one(t):
                key,p,im=t
                if im:assert sha(im)[:24]==key
                reqs=[GenerationRequest('[MATH]\n'+p+'\n'+pp.ANSWER_TRIGGER,image=im,max_tokens=32),
                      GenerationRequest(format_user(p,im,False),image=im,max_tokens=192),
                      GenerationRequest(format_user(p,im,True),image=im,max_tokens=192)]
                reply=await eng.generate_many(reqs,max_inflight=2,deadline=time.monotonic()+30)
                assert all(reply)
                ret=[]
                for method,r in zip(('raw','template_off','template_on'),reply):
                    ids=list(r.token_ids)
                    close=ids.index(248069)if 248069 in ids else None
                    clean=tok.decode(ids[close+1:]if close is not None else ids,skip_special_tokens=True).strip()
                    valid=bool(close and tok.decode(ids[:close],skip_special_tokens=True).strip()and clean and r.finish_reason=='stop')
                    final=clean if (method!='template_on'or valid)and len(clean)<64 and r.finish_reason=='stop'else ''
                    import re
                    if not re.fullmatch(r'[-+]?\d+(?:\.\d+)?',final):final=''
                    ret.append(dict(id=key,method=method,visual=bool(im),n=len(ids),close=close,closed_nonempty=valid,
                      finish=r.finish_reason,answer=final,ms=round(r.elapsed_ms,2)))
                return ret
            counts=collections.Counter()
            with (out/'pilot.jsonl').open('x')as f:
                for k in range(0,len(tests),2):
                    gate()
                    for result in await asyncio.gather(*(one(v)for v in tests[k:k+2])):
                        for x in result:
                            print(json.dumps(x),file=f,flush=True)
                            counts[x['method'],x['finish'],x['visual'],x['closed_nonempty'],bool(x['answer'])]+=1
                    if k%8==6:print(now(),'completed',k+2,flush=True)
    print(counts,flush=True)
    (out/'finish.json').write_text(json.dumps(dict(model=expected,sha=w.sha(out/'pilot.jsonl'),cases=len(tests))))
if __name__=='__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES=sys.argv[1],CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false')
    asyncio.run(run(int(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])))
