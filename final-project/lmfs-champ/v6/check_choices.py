from train_gate import *
import statistics
data=read(D/'choice_preds.jsonl')
byid={(x['id'],x['order']):x for x in data}
truth=json.loads((D/'choice_answer.json').read_text('utf8'))
assert len(byid)==len(data)==4*len(truth)==1228
s=Counter(); kept=[]
for rid,y in truth.items():
    gold='ABCD'.index(y['answer'])
    s['n']+=1
    def decode(order):
        r=byid[rid,order]
        l=r.get('answer','').strip()
        if l not in list('ABCD'):return -1
        where=order if order!='text' else '0123'
        return int(where['ABCD'.index(l)])
    preds=[decode(o) for o in ('0123','2301','1302')]
    s['direct']+=int(preds[0]==gold)
    s['unanimous_correct']+=int(preds==[gold]*3)
    s['text_correct']+=int(decode('text')==gold)
    s['order_changed']+=int(len(set(preds))!=1)
    p=[]
    for o in ['0123','2301','1302']:
        lp=byid[rid,o].get('lp') or {}
        if set(lp)!=set('ABCD') or not all(math.isfinite(x) for x in lp.values()):continue
        t=[lp['ABCD'[o.index(str(i))]] for i in range(4)]
        v=[math.exp(x-max(t)) for x in t];p.append([x/sum(v) for x in v])
    if len(p)!=3:continue
    s['complete_lp']+=1
    mean=[statistics.mean(seq) for seq in zip(*p)]
    s['mean_correct']+=int(mean.index(max(mean))==gold)
    if preds==[gold]*3 and decode('text')!=gold and decode('text')>=0:
        kept.append(dict(id=rid,teacher=mean,target=y['answer'],split='train',group=y['group_id']))
s['stable_visual']=len(kept)
print(s)
(D/'choice_audit.json').write_text(json.dumps(s,indent=2)+'\n','utf8')
(D/'choice_verified.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in kept),'utf8')
