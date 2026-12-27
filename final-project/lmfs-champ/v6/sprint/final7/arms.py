"""V7 final ablation. This wrapper changes only the two coefficients of the pinned trainer."""
from pathlib import Path
import hashlib, json, math, os, sys
D=Path(__file__).resolve().parent.parent
V=D/'v71'
mix={'z7ce':(0.,0.),'z7lang':(.12,0.),'z7vis':(0.,.15),'vh71':(.12,.15)}
def signed(f,h):
    b=(V/f).read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    return b.decode()
def mkfit():
    s=signed('fit.sh','ccec70c026296c08d4446e5f93da88aee007dad34034dc41efe37d2b340c0d07')
    for a,b in [
      ('job=vh71',"""export ARM="$1"
case "$ARM" in z7ce|z7lang|z7vis) job="$ARM";; *) exit 8;; esac
test ! -e final7/stop
grep -q '^done 0 ' vh71/exit"""),
      ('v71/train_hidden.py --model','final7/arms.py --model'),
      ("d=Path('vh71/checkpoints')","import os\nd=Path(os.environ['ARM'])/'checkpoints'"),
      ('test ! -e stop\nphase=merge','python3 -B final7/arms.py check "$job"\ntest ! -e stop; test ! -e final7/stop\nphase=merge'),
      ("p=Path('vh71')","import os\np=Path(os.environ['ARM'])")]:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    with (D/'final7/arm.sh').open('x',newline='\n') as f:f.write(s)
def check(name):
    path=D/name/'checkpoints'
    r=json.loads((path/'report.json').read_bytes())
    a=json.loads((path/'hidden_metrics.json').read_bytes())
    ref=json.loads((D/'vh71/checkpoints/report.json').read_bytes())
    before=ref['records'][0]
    rec=r['records'][0]
    assert all(r[k]==ref[k] for k in ('dataset_hash','init_adapter_from','mode','step','epoch','sampler_offset','choice_loss'))
    assert rec['before']==before['before'] and rec['physical_gpu']==before['physical_gpu']==4
    assert a['mix']==dict(zip(['language','visual'],mix[name]))
    keys=('step','samples','sample_ids','sample_token_counts','tokens','supervised_tokens','image_batch','sampler_offset')
    stream=lambda rec:[{k:x[k] for k in keys}for x in rec['steps']]
    assert stream(rec)==stream(before) and len(rec['steps'])==96
    measures={k:a['sums'][k]*c for k,c in a['mix'].items()}
    observed=math.fsum(x['loss']*x['samples'] for x in rec['steps'])
    error=observed-a['sums']['ce']-sum(measures.values())
    assert abs(error)<.001
    assert all((v>0)==bool(a['mix'][k]) for k,v in measures.items())
    m=dict(arm=name,init=rec['before'],after=rec['after'],steps=len(rec['steps']),
           ordered_stream=hashlib.sha256(json.dumps(stream(rec),sort_keys=True).encode()).hexdigest(),
           raw_sums=a['sums'],coefficients=a['mix'],contributions=measures,
           probe_gradient_raw=a['probe_gradient'],probe_gradient_scaled={k:v*a['mix'][k]for k,v in a['probe_gradient'].items()},
           objective=observed,residual=error,supervised=sum(x['supervised_tokens']for x in rec['steps']),
           avg_grad_norm=sum(x['grad_norm']for x in rec['steps'])/len(rec['steps']),
           peak_held=rec['peak_reserved'],teacher=a['feature_hash'],train_probe={k:a[k] for k in ('before','after')})
    with (D/'final7'/f'{name}.metrics.json').open('x')as f:json.dump(m,f,indent=2)
    print(name,measures,observed,error)
def train():
    assert Path.cwd()==D and __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='4'
    name=os.environ['ARM']
    assert name in mix and name!='vh71'
    signed('train_hidden.py','5437c0328b096d144905dbc3d160681678d78884d69db64010b4875883c52529')
    signed('hidden_loss.py','d60ec722f7685fc5ec30f017e75562ad8538c425e15bdf940ed04f853875f23e')
    sys.path.insert(0,str(V))
    import hidden_loss,train_hidden
    assert train_hidden.MIX is hidden_loss.MIX and train_hidden.MIX=={'language':.12,'visual':.15}
    train_hidden.MIX.update(language=mix[name][0],visual=mix[name][1])
    print('weighted objectives',train_hidden.MIX,flush=True)
    train_hidden.main()
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='prepare':mkfit()
    elif sys.argv[1]=='check':check(sys.argv[2])
    else:train()
