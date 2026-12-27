"""One V7.1 runtime; only the seeded sampler and physical slot differ across runs."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import json,hashlib
D=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
t=D/'runtime'
release=json.loads((D.parent/'gen2_matrix_6.json').read_bytes())['runs']['mb_tuning']
cfg=dict(release['recipe']['settings'],V71_FLEX='1',V71_IMAGES='1',V71_EXACT='1',V71_ARC_CHECK='1')
assets={p.relative_to(t).as_posix():p.read_bytes()for p in t.rglob('*')if p.is_file() and p.suffix in ('.py','.jinja','.sh') and p.name!='launch_vllm.py'}
assert sha(assets['contracts/prompt_protocol.py'])=='0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473'
assert len(assets)>28
new=dict(name='vh71',weight_origin='vh71',policy='policy08',settings=cfg,trace_schema=1,
    weights_sha256='3064e7f22a0dbbb5a3beab3d0ca8a6f04f1f5c5cf36f5231a1a7f21b5fa77ca5')
(t/'candidate.json').write_text(json.dumps(new,indent=2),'utf8')
assets['candidate.json']=(t/'candidate.json').read_bytes()
for k,b in assets.items():
    if k.endswith('.py'):compile(b,k,'exec')
desc=dict(source='fix04',version='flex71',weight=new['weights_sha256'],files={k:sha(b) for k,b in assets.items()},settings=cfg)
for name in ['worker.py','prepare_live.py','train_hidden.py','hidden_loss.py','fit.sh','qengine_export.py','features.npz']:
    desc[name]=sha((D/name).read_bytes())
with ZipFile(D/'flex71.zip','x')as z:
    for n,b in sorted(assets.items()):
        info=ZipInfo(n,(2026,12,24,0,0,0));info.external_attr=0o100600<<16
        z.writestr(info,b,compress_type=ZIP_DEFLATED)
desc['snapshot']=sha((D/'flex71.zip').read_bytes())
(D/'frozen.json').write_bytes(json.dumps(desc,indent=2,sort_keys=True).encode())
print(json.dumps({k:desc[k]for k in ('snapshot','worker.py','prepare_live.py')}))
