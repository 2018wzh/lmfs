"""Paired retention trial. Identical objective/stream at fixed LR, change only the updated stack half."""
import os,hashlib
class Layers:
    def __init__(self,model):
        import re,collections
        self.part=os.environ['job'];assert self.part in ('z7upper','z7lower','z7attn')
        self.frozen=[];self.kept=[];self.counts=collections.Counter()
        for name,p in model.named_parameters():
            if not p.requires_grad:continue
            m=re.search(r'\.language_model\.layers\.(\d+)\.',name)
            assert m is not None and 'lora_'in name,name
            block=int(m[1])
            live=block>=16 if self.part=='z7upper'else block<16 if self.part=='z7lower'else ('.self_attn.'in name or '.linear_attn.' in name)
            if live:self.kept.append((name,p))
            else:self.frozen.append((name,p))
            self.counts[block]+=1
        assert sorted(self.counts)==list(range(32)) and len(self.kept)+len(self.frozen)==400
        assert len(self.kept)>0 and len(self.frozen)>0
        self.start=self.digest()
        print('frozen control',self.part,len(self.kept),len(self.frozen),flush=True)
    def digest(self):
        h=hashlib.sha256()
        for k,v in self.frozen:
            h.update(k.encode());h.update(v.detach().cpu().contiguous().view(-1).numpy().tobytes())
        return h.hexdigest()
    def filter(self):
        # grad=None makes AdamW skip the weight-decay step as well as the update.
        for _,v in self.frozen:v.grad=None
    def report(self,path):
        import json
        after=self.digest()
        assert self.start==after
        with (path/'layers.json').open('x')as f:
            json.dump(dict(variant=self.part,unchanged=after,live_count=len(self.kept),frozen_count=len(self.frozen),per_block=self.counts),f,indent=2)
        print('unchanged layer checksum verified',after,flush=True)
def stage():
    from pathlib import Path
    z=Path(__file__).resolve().parent
    h=lambda b:hashlib.sha256(b).hexdigest()
    b=(z/'train_retain.py').read_bytes();assert h(b)=='74ac5c41188dd51394e4d778aa2c261663d7002190f0081ea380a1fe3f1eb066'
    s=b.decode()
    s=s.replace('    guard=Retain(rows)','    from layer_control import Layers\n    layer_controls=Layers(model)\n    guard=Retain(rows)')
    s=s.replace('        norm=torch.nn.utils.clip_grad_norm_', '        layer_controls.filter()\n        norm=torch.nn.utils.clip_grad_norm_')
    s=s.replace('        guard.save(args.out)','        layer_controls.report(args.out)\n        guard.save(args.out)')
    s=s.replace("native_format='qwen82_frozen_replay_v1'","native_format='qwen82_frozen_replay_v1',subset=os.environ['job']")
    assert s.count('layer_controls')==3
    compile(s,'train_layer.py','exec')
    raw=(z/'fit_retain.sh').read_bytes();assert h(raw)=='5206d7f220b46710f0434bd67568c27a44a6b9cdd694938a9906a56fc7892241'
    sh=raw.decode().replace('z7retain) lr=1.2e-5;; z7retainlow) lr=6e-6;;','z7upper|z7lower|z7attn) lr=1.2e-5;;')
    sh=sh.replace('final7/train_retain.py','final7/train_layer.py')
    sh=sh.replace(h(b),h((z/'layer_control.py').read_bytes())+'  final7/layer_control.py\n'+h(s.encode()))
    assert 'z7upper|z7lower' in sh and 'train_layer.py'in sh
    for name,text in [('train_layer.py',s),('fit_layer.sh',sh)]:
        dest=z/name
        if dest.exists():assert dest.read_text()==text
        else:dest.write_bytes(text.encode())
        print(name,h(text.encode()))
if __name__=='__main__':stage()
