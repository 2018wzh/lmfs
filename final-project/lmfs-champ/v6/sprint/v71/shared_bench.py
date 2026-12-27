"""Authorized slot only. Measure launch, peak, burst throughput and cancellation. Synthetic data."""
from pathlib import Path
import asyncio, os, json, math, subprocess, statistics, time, sys, io, socket
from worker_fix03 import HOUSE, LOCAL, conf, guard, idle, valid_name, sha, UUIDS
from PIL import Image
import httpx

async def run(slot,label,tag):
    assert slot in UUIDS and os.environ['CUDA_VISIBLE_DEVICES']==str(slot)
    assert __debug__
    env,stock,banks,py,lock=conf(slot)
    path=HOUSE/valid_name(label)
    assert Path(sys.prefix).resolve()==py.parent.parent.resolve()
    model=stock/'model' if tag=='stock' else HOUSE/valid_name(tag)/'model'
    if tag!='stock':
        m=json.loads((model.parent/'approved.json').read_text())
        assert m['argmax_rate']==1 and m['clean'] and m['weight']==sha(model/'model.safetensors')
    runtime=HOUSE/'fix03'
    sys.path.insert(0,str(env))
    sys.path.insert(0,str(runtime))
    from serving import launch_vllm as engine
    from eval import eval_dev as ev
    from serving.backend import VLLMBackend, GenerationRequest
    from shared_profile import configure
    from transformers import AutoTokenizer
    import importlib.metadata as md
    assert md.version('vllm')=='0.35.0'
    assert Path(engine.__file__).resolve().is_relative_to(env)
    tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
    lease=guard(slot,lock)
    path.mkdir()
    port=18950+slot
    with socket.socket() as s:s.bind(('127.0.0.1',port))
    cmd=engine.command
    def smi():
        n=subprocess.check_output(['nvidia-smi','-i',str(slot),'--query-gpu=uuid,memory.total,memory.used','--format=csv,noheader,nounits'],text=True,timeout=4)
        key,total,used=n.strip().split(', ')
        assert key==UUIDS[slot]
        return int(total),int(used)
    total,initial=smi()
    limit=int(os.getenv('LMFS_MAX_ACTIVE','4'))
    def make(*a):return configure(cmd(*a),total,active=limit)[0]
    engine.command=make
    samples=[initial]
    events=[]
    def write():
        (path/'summary.json').write_text(json.dumps(dict(slot=slot,gpu=UUIDS[slot],tag=tag,argv=make(port,str(model),8192),
          parameters=configure(cmd(port,str(model),8192),total,active=limit)[1],samples=len(samples),
          initial_mib=initial,peak_mib=max(samples),cases=events),indent=2))
    async def monitor():
        while True:
            samples.append((await asyncio.to_thread(smi))[1])
            await asyncio.sleep(.22)
    t=asyncio.create_task(monitor())
    try:
        async with engine.Server(port,path/'vllm.log',str(model),8192) as server:
            async with VLLMBackend(str(model),port,tokenizer=tok) as client:
                await client.warmup()
                cancel=await ev.cancel_pressure(client)
                events.append(dict(scenario='cancel',probes=len(cancel),running_after=max(x['running_requests_after'] for x in cancel),
                    next_max_ms=max(x['next_elapsed_ms'] for x in cancel)))
                write()
                data=io.BytesIO()
                Image.new('RGB',(448,448),(83,91,50)).save(data,format='PNG')
                im=data.getvalue()
                prompt=' '.join(['Compose a new short list.']*840)
                count=len(tok.encode(prompt,add_special_tokens=False))
                assert 4096<count<7890
                for scenario in ['text48','image_score','text192','long_prefill']:
                    for n in [1,2,4]:
                        times=[];first=[];rates=[];length=48 if scenario=='text48' else 192 if scenario=='text192' else 12
                        for j in range(5 if scenario!='long_prefill' else 3):
                            start=time.monotonic()
                            if scenario=='image_score':
                                res=await asyncio.gather(*(client.score('色块 '+str(i)+' 答案：',tuple(range(32,41)),im) for i in range(n)))
                                assert all(len(x.probs)==9 and abs(sum(x.probs)-1)<1e-5 for x in res)
                            else:
                                reqs=[GenerationRequest((prompt if scenario=='long_prefill' else 'Generate a numbered list of subtle colors. ') + str(i)+' / '+str(j),max_tokens=length,ignore_eos=True) for i in range(n)]
                                res=await client.generate_many(reqs,max_inflight=n,deadline=start+18)
                                assert all(x is not None and len(x.token_ids)==length for x in res)
                            dt=time.monotonic()-start
                            if j==0:continue
                            times.append(dt*1000)
                            if scenario!='image_score':
                                first.extend(r.ttft_ms for r in res if r.ttft_ms is not None)
                                rates.append(n*length/dt)
                        entry=dict(scenario=scenario,n=n,batches=len(times),median_ms=round(statistics.median(times),2),
                             maximum_ms=round(max(times),2),ttft_median_ms=round(statistics.median(first),2) if first else None,
                             aggregate_tps=round(statistics.median(rates),2) if rates else None,
                             long_tokens=count if scenario=='long_prefill' else None)
                        events.append(entry);print(entry,flush=True);write()
                m=(await client.client.get('/metrics')).text
                num=sum(float(x.rsplit(' ',1)[1]) for x in m.splitlines() if x.startswith('vllm:num_preemptions_total{'))
                events.append(dict(scenario='finish',preemptions=num,errors_400=(path/'vllm.log').read_text(errors='ignore').count('400 Bad Request')))
    finally:
        t.cancel()
        await asyncio.gather(t,return_exceptions=True)
        write()
    assert not any('CUDA out of memory' in s for s in (path/'vllm.log').read_text(errors='ignore').splitlines())
    assert max(samples)*2**20<20_000_000_000 and len(events)==14 and not events[-1]['errors_400'] and events[-1]['preemptions']==0
    with socket.socket() as s:assert s.connect_ex(('127.0.0.1',port))!=0
    (path/'exit').write_text('passed')
    print('OK',max(samples),'MiB',flush=True)
if __name__=='__main__':asyncio.run(run(int(sys.argv[1]),sys.argv[2],sys.argv[3]))
