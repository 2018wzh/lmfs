"""Only original synthetic non-training diagrams. Export generated programs to the local sandbox grader."""
import json,asyncio,os,sys,shutil,hashlib,tarfile,time
from pathlib import Path
from worker_fix02 import HOUSE,LOCAL,UUIDS,conf,valid_name,sha,guard,idle
assert not LOCAL and __debug__
def extract():
    p=HOUSE/'probe_inputs.tgz'
    assert sha(p)=='61cb61121c50b88a98404ba6039b23a8780e185707ea208e452981bb78e5ce6f'
    root=HOUSE/'transfer_inputs'
    root.mkdir()
    with tarfile.open(p,'r:gz') as z:
        names=z.getnames()
        assert len(names)==len(set(names))==97
        for entry in z.getmembers():
            target=root/entry.name
            assert entry.isfile() and target.resolve().parent==root and (entry.name=='tasks.json' or entry.name.endswith('.png'))
            target.write_bytes(z.extractfile(entry).read())
    assert sha(root/'tasks.json')=='7806978cc9d72c0eaa3332562bbf40921c1064ce2e2b4acb24da30a39a4a4201'
    print('synthetic payload only',len(names),flush=True)
async def run(g,tag,label):
    tag=valid_name(tag);label=valid_name(label)
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(g) and g in UUIDS
    base,_,_,py,lock=conf(g)
    assert (HOUSE/tag/'approved.json').is_file()
    m=json.loads((HOUSE/tag/'approved.json').read_text())
    assert m['argmax_rate']==1.0 and m['clean'] and m['weight']==sha(HOUSE/tag/'model/model.safetensors')
    root=HOUSE/'transfer_inputs'
    assert sha(root/'tasks.json')=='7806978cc9d72c0eaa3332562bbf40921c1064ce2e2b4acb24da30a39a4a4201'
    q=json.loads((root/'tasks.json').read_text())
    assert len(q)==96 and all(set(t)=={'id','image','prompt'} for t in q)
    solver=HOUSE/(tag+'_full')/'runner'
    assert sha(solver/'contracts/prompt_protocol.py')=='0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473'
    sys.path.insert(0,str(solver))
    from serving.backend import GenerationRequest,VLLMBackend
    from serving.launch_vllm import Server
    from contracts import prompt_protocol as pp
    from eval.eval_dev import cancel_pressure
    out=HOUSE/label
    lease=guard(g,lock)
    if out.exists():
        assert not (out/'predictions.jsonl').exists() and not (out/'finished').exists()
        if (out/'loopback.log').exists():
            assert not (out/'warmup_failure.log').exists()
            (out/'loopback.log').rename(out/'warmup_failure.log')
    else:out.mkdir()
    port=18980+g
    loc=str(HOUSE/tag/'model')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(loc,local_files_only=True)
    assert idle(g)
    async with Server(port,out/'loopback.log',loc,8192) as server:
        async with VLLMBackend(loc,port,tokenizer=tokenizer) as engine:
            await engine.warmup()
            tests=await cancel_pressure(engine)
            assert len(tests)==5
            async def one(item):
                im=root/item['image']; b=im.read_bytes()
                assert im.resolve().parent==root and sha(im).startswith(item['id'])
                prompt=item['prompt']
                tasks=[GenerationRequest('[MATH]\n'+prompt+'\n'+pp.ANSWER_TRIGGER,image=b,max_tokens=32),
                       GenerationRequest(pp.build_math_calc_prompt(prompt),image=b,max_tokens=160)]
                ans,prog=await engine.generate_many(tasks,max_inflight=2,deadline=time.monotonic()+12)
                assert ans and prog
                return dict(id=item['id'],image_sha256=sha(im),direct=ans.text,program=prog.text,direct_tokens=len(ans.token_ids),
                    program_tokens=len(prog.token_ids),direct_finish=ans.finish_reason,program_finish=prog.finish_reason)
            with (out/'predictions.jsonl').open('x') as fp:
                for i in range(0,96,2):
                    batch=await asyncio.gather(*(one(item) for item in q[i:i+2]))
                    for row in batch:print(json.dumps(row,ensure_ascii=False),file=fp,flush=True)
                    if (i+2)%12==0:print('done',i+2,flush=True)
    (out/'finished').write_text(m['weight'])
if __name__=='__main__':
    if sys.argv[1]=='extract':extract()
    else:asyncio.run(run(int(sys.argv[1]),sys.argv[2],sys.argv[3]))
