"""Score public inputs only with two models frozen before this check."""
import asyncio,os,sys,json,hashlib
from pathlib import Path
from serving.launch_vllm import Server
from review_infer import main as infer
async def run():
    p=Path('review7')
    lock=json.loads((p/'frozen.json').read_text())
    assert set(lock)=={'reference','candidate'}
    assert len({v['sha'] for v in lock.values()})==2
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    for label,d in lock.items():
        assert d['folder'] in ('pilot','arc_only','b4_run/e1','b4_run/e2','b5_run')
        model=(Path(d['folder'])/'merged').resolve()
        report=json.loads((model.parent/'merge.json').read_text())
        assert report['merged']['files']['model.safetensors']==d['sha']
        assert not report['residual_lora'] and report['comparison']['argmax_rate']==1
        out=p/(label+'.jsonl')
        print(label,d,flush=True)
        async with Server(18573,p/(label+'.log'),str(model),8192):
            sys.argv=['review_infer.py','--out',str(out),'--port','18573','--model',str(model)]
            await infer()
        assert len(out.read_text().splitlines())==70
    print('finished',flush=True)
asyncio.run(run())
