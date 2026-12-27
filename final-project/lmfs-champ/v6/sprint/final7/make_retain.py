"""Reproduce the supervised native run at the same sampling order with a frozen MB teacher on replay."""
from pathlib import Path
import hashlib
Z=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
def main():
    src=(Z/'train82b.py').read_bytes()
    assert sha(src)=='74b566bbdce550564b4cf433f5978b7924edb3dbce2bce7a98aabf67f4d7fb0b'
    s=src.decode()
    s=s.replace("native_format='qwen82'","native_format='qwen82_frozen_replay_v1'")
    s=s.replace('    step=start\n    def save(path):','''    from preserve import Retain
    saved=rng_state()
    guard=Retain(rows)
    guard.snapshot(model,rows,lambda r:prepare(r,processor,device,args.max_length,False,root))
    torch.set_rng_state(saved['cpu']);torch.cuda.set_rng_state(saved['cuda'])
    random.setstate(saved['python']);np.random.set_state(saved['numpy'])
    step=start
    def save(path):''')
    s=s.replace('                assert torch.isfinite(loss);(loss/count).backward()', '''                loss=guard.loss(row,loss,output.logits,labels,positions)
                assert torch.isfinite(loss);(loss/count).backward()''')
    s=s.replace('        final.mkdir()','        guard.save(args.out)\n        final.mkdir()')
    assert s.count('guard.')==3
    compile(s,'train_retain.py','exec');(Z/'train_retain.py').write_bytes(s.encode())
    print(sha(s.encode()))
    b=(Z/'fit82.sh').read_text()
    b=b.replace('z7native','"$job"')
    b=b.replace("Path('\"$job\"/checkpoints')","Path(__import__('os').environ['job'])/'checkpoints'")
    b=b.replace("Path('\"$job\"')","Path(__import__('os').environ['job'])")
    b=b.replace('test ! -e "$job";',"""case "$1" in z7retain) lr=1.2e-5;; z7retainlow) lr=6e-6;; *) exit 43;; esac
export job="$1"
test ! -e "$job";""")
    b=b.replace('--lr 1.2e-5','--lr "$lr"')
    b=b.replace('final7/train82b.py','final7/train_retain.py')
    b=b.replace(sha(src),sha((Z/'preserve.py').read_bytes())+'  final7/preserve.py\n'+sha(s.encode()))
    b=b.replace('assert len(steps)==96 and all(','''prev=json.load(open('z7native/checkpoints/report.json'))['records'][0]['steps']
assert all(x['sample_ids']==y['sample_ids'] and x['sample_token_counts']==y['sample_token_counts'] and x['supervised_tokens']==y['supervised_tokens']for x,y in zip(prev,steps))
assert json.load(open(p/'preserve.json'))['summary']['retention_rows']==256
assert len(steps)==96 and all(''')
    b=b.replace('>"$D/"$job"/exit"','>"$D/$job/exit"')
    b=b.replace('echo "done "$job"','echo "done $job')
    b=b.replace('"$D/"$job"/','"$D/$job/')
    assert b.count('case "$1"')==1
    for part in b.split("<<'PY'\n")[1:]:compile(part.split('\nPY\n')[0],'check','exec')
    (Z/'fit_retain.sh').write_bytes(b.encode());print(sha(b.encode()))
if __name__=='__main__':main()
