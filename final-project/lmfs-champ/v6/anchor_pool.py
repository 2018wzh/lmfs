"""Create cue-to-text supervision only from training book groups. Only the student memorizes verses."""
import hashlib,sys,json,random,math
from collections import Counter,defaultdict
from train_gate import V,D,Checks,sha,pp,read
from engine.harness.poem_anchor import recall_prompt,align,hints
def make():
    rng=random.Random(620261)
    src=V/'raw/shijing.json'
    assert sha(src)=='3c7ca54d59424542ada99adfcc85420287fbbd5c8a511e9baf705cb2b04051e7'
    trainfile=V/'evidence/b4/train.jsonl'
    assert sha(trainfile)=='f8e17a24beb3d9bf6c817804d424a91be549ccaa4c8709c28f9b06e6467deadd'
    original=read(trainfile)
    groups={r['meta']['group_id'] for r in original if r['kind']=='poem'}
    assert len(groups)==228
    hold={r['meta']['group_id'] for split in ['dev','check'] for r in read(V/f'verses/{split}.jsonl')}
    assert groups.isdisjoint(hold)
    guard=Checks()
    raw=json.loads(src.read_text('utf8'))
    all_cues=defaultdict(set)
    pool=[]
    skipped=Counter()
    for book in raw:
        group='poem:'+book['title']
        if group not in groups:continue
        content=book['content']
        lines=[pp.strip_non_cjk(l) for l in content]
        text=''.join(lines)
        if not (12<=len(text)<=240) or any('□' in l for l in content):skipped['size']+=1;continue
        cue_list=[]
        for n in [8,4,12]:
            for i,l in enumerate(lines):
                if len(l)>=n:
                    cue_list.extend((l[:n],l[-n:]))
        for fragment in dict.fromkeys(cue_list):
            all_cues[fragment].add(text)
        pool.append((group,text,content,list(dict.fromkeys(cue_list))))
    anchors=defaultdict(list)
    for group,text,body,cues in pool:
        for cue in cues:
            if len(all_cues[cue])>1:skipped['ambiguous']+=1;continue
            key=hashlib.sha256((text+'|'+cue).encode('utf8')).hexdigest()[:24]
            rec=dict(id='v6anchor_'+key,kind='poem',prefix='[POEM]',image='',prompt=recall_prompt(cue),target=text,
                meta=dict(split='train',group_id=group,mode='anchor',source='public_training_book'))
            if guard.admit(rec,V):
                anchors[group].append(rec)
            else:skipped['guard']+=1
        for idx in (0,len(body)-1):
            partial=list(body)
            partial[idx]=''.join('＿' if pp.strip_non_cjk(c) else c for c in body[idx])
            p=pp.build_poem_prompt('\n'.join(partial))
            found=align(p,text)
            if found!=pp.strip_non_cjk(body[idx]):raise ValueError('training roundtrip')
    chosen=[]
    for position in range(12):
        order=sorted(anchors)
        rng.shuffle(order)
        for group in order:
            if len(anchors[group])>position:chosen.append(anchors[group][position])
    assert len(chosen)>1000
    rng.shuffle(original)
    rows=chosen[:min(len(chosen),1440)]
    context=[x for x in original if x['kind']=='poem' and x['meta']['mode']=='context']
    pre=[x for x in context if pp.extract_poem_skeleton(x['prompt']).has_prefix_blanks]
    post=[x for x in context if pp.extract_poem_skeleton(x['prompt']).has_suffix_blanks]
    common=[x for x in original if x['kind']!='poem']
    n=2560-len(rows)-len(common)
    rows+=pre[:math.ceil(n*.66)]+post[:n-math.ceil(n*.66)]+common
    assert len(rows)==2560 and len({r['id'] for r in rows})==2560
    rng.shuffle(rows)
    folder=D/'pools/p2';folder.mkdir(exist_ok=True,parents=True)
    out=folder/'train.jsonl'
    data=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows).encode()
    if out.exists():assert out.read_bytes()==data
    out.write_bytes(data)
    report=dict(tag='p2',kinds=Counter(r['kind'] for r in rows),modes=Counter(r['meta']['mode'] for r in rows if r['kind']=='poem'),
        admitted_groups=len(anchors),used_groups=len({r['meta']['group_id'] for r in rows if r['meta'].get('mode')=='anchor'}),
        dropped=skipped,sha256=sha(out),n=len(rows))
    print(report)
    (folder/'manifest.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
if __name__=='__main__':make()
