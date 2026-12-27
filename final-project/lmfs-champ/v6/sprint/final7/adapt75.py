"""Reproduce matched runs with identical optimizer/sampling. No modification of earlier trainers."""
from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def generate():
    s=(D.parent/'v71/train_hidden.py').read_bytes()
    assert sha(s)=='5437c0328b096d144905dbc3d160681678d78884d69db64010b4875883c52529'
    s=s.decode()
    pairs=[
      ('from hidden_loss import Transfer, PIN, MIX','from joint_loss import Joint, PIN, MIX'),
      ('kd=Transfer(base,rows,Path(__file__).parent,dataset_hash,device)','preparation_rng=rng_state()\n    kd=Joint(base,rows,dataset_hash,device)'),
      ('    kd.gradient_test(model,prep)','''    kd.gradient_test(model,prep)
    torch.set_rng_state(preparation_rng['cpu']);torch.cuda.set_rng_state(preparation_rng['cuda'])
    random.setstate(preparation_rng['python']);np.random.set_state(preparation_rng['numpy'])'''),
      ('''                auxiliary,weight,domain=kd.loss(row,features)
                loss=ce+weight*auxiliary
                aux_sums[domain]+=auxiliary.detach().item()''','''                terms=kd.losses(row,features)
                loss=ce
                for domain,extra in terms.items():
                    loss=loss+MIX[domain]*extra
                    aux_sums[domain]+=extra.detach().item()'''),
      ('    assert step==96 and dict(kd.count)==dict(language=421,visual=347)','    assert step==64 and dict(kd.count)==dict(joint=250,replay_ce=262)'),
      ('kd.report.update(rows=dict(kd.count),steps=step,sums=', 'kd.report.update(rows=dict(kd.count),steps=step,per_step=loss_history,sums=')]
    for x,y in pairs:
        assert s.count(x)==1,x
        s=s.replace(x,y)
    compile(s,'train_joint.py','exec')
    return s
def sh():
    p=D/'fit73.sh'
    assert sha(p.read_bytes())=='ada20f9561f366a33a2b340447e77777b821a9e3b5e17faf1557b68e38499605'
    s=p.read_text()
    m=json.loads((D/'h75/features.json').read_bytes())
    assert m['npz_sha256']==sha((D/'h75/features.npz').read_bytes())
    names=['train_joint.py','joint_loss.py','h75/features.json','h75/features.npz']
    checks='\n'.join(sha((D/name).read_bytes())+'  final7/'+name for name in names)
    for a,b in [('job="z7$1"','job="z7h$1"'),('test ! -e "$job";',"""grep -q '^done 0 ' "z7$kind/exit"
test ! -e "$job";"""),
        ('echo \'ed823f',"echo '"+checks+"\ned823f"),('train4/train/train_lora.py --model','final7/train_joint.py --model'),
        ('''if kind=='script':
    prev=json.load(open('z7reader/study.json'))
    assert prev['order']==stats['order'] and prev['before']==stats['before']''','''prev=json.load(open('z7'+kind+'/study.json'))
assert all(prev[k]==stats[k]for k in ('order','before','tokens','supervised_tokens','dataset','rows','steps'))
assert prev['after']!=stats['after']
a=json.load(open(p/'checkpoints/hidden_metrics.json'))
assert a['arm']==kind and a['rows']==dict(joint=250,replay_ce=262)
assert len(a['per_step'])==64
assert all(a['probe_gradient'][k]>0 and a['sums'][k]>0 for k in a['mix'])
stats['weighted']={k:v*a['sums'][k]for k,v in a['mix'].items()}
stats['objective_residual']=stats['loss']*512-a['sums']['ce']-sum(stats['weighted'].values())
assert abs(stats['objective_residual'])<.001''')]:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
if __name__=='__main__':
    for name,fn in [('train_joint.py',generate),('fit75.sh',sh)]:
        text=fn().encode()
        p=D/name
        if p.exists():assert p.read_bytes()==text
        else:p.write_bytes(text)
        print(name,sha(text))
