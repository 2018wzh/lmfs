"""Synthetic loopback service timings. No tasks, answer keys, or external endpoints."""
from pathlib import Path
import asyncio,os,statistics,time,sys,json,math,io,subprocess
from PIL import Image
from serving.backend import VLLMBackend,GenerationRequest

def percentile(items,p):
    return round(sorted(items)[max(0,math.ceil(p*len(items))-1)],2)

async def main(out):
    assert out.parent.is_dir() and not out.exists()
    gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,name','--format=csv,noheader'],text=True).strip()
    assert gpu=='GPU-7680f438-f96d-00f7-766d-b0787597d204, NVIDIA L40'
    b=io.BytesIO()
    Image.new('RGB',(384,384),'#793542').save(b,format='PNG')
    synthetic=b.getvalue()
    record={'model':'team-model','gpu':'L40','endpoint':'local','cases':[]}
    async with VLLMBackend('team-model',18084) as client:
        assert (await client.client.get('/v1/models')).json()['data'][0]['id']=='team-model'
        for n in (1,2,4,6,8):
            for scenario in ('fixed_48','shared_image_choice'):
                ttft=[];latency=[];spans=[];speeds=[]
                for it in range(5):
                    t=time.monotonic()
                    if scenario=='fixed_48':
                        tasks=[GenerationRequest(f"Independent synthetic timing request {it} {i}. Continue a list of numbers up to 100. ",max_tokens=48,ignore_eos=True) for i in range(n)]
                        replies=await client.generate_many(tasks,max_inflight=n,deadline=t+10)
                        assert len(replies)==n and all(r is not None and len(r.token_ids)==48 for r in replies)
                    else:
                        replies=await asyncio.gather(*(client.score(f"合成色块 {it} {i}，任选一个字母。答案：",tuple(range(32,41)),synthetic) for i in range(n)))
                        assert all(len(r.probs)==9 and abs(sum(r.probs)-1)<1e-5 for r in replies)
                    dt=time.monotonic()-t
                    if it==0:continue
                    if scenario=='fixed_48':
                        ttft.extend(r.ttft_ms for r in replies if r.ttft_ms is not None)
                        speeds.append(48*n/dt)
                    latency.extend(r.elapsed_ms for r in replies)
                    spans.append(dt*1000)
                entry=dict(n=n,scenario=scenario,timed_batches=len(spans),batch_median_ms=round(statistics.median(spans),2),
                    request_p95_ms=percentile(latency,.95),ttft_p50_ms=percentile(ttft,.5) if ttft else None,
                    aggregate_tokens_s=round(statistics.median(speeds),2) if speeds else None)
                print(entry,flush=True)
                record['cases'].append(entry)
    out.write_text(json.dumps(record,indent=2)+'\n','utf8')

if __name__=='__main__':asyncio.run(main(Path(sys.argv[1]).resolve()))
