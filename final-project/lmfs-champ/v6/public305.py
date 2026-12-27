"""Separately authorized closed-book public-corpus experiment. No competition prompts, masks, or eval files."""
from collections import defaultdict, Counter
from train_gate import D,V,pp,sha,Checks,read
from engine.harness.poem_anchor import recall_prompt
import json,random,hashlib,re
from pathlib import Path

def make(pool='p305'):
    assert pool=='p305'
    script_source=V/'raw/shijing.json'
    assert sha(script_source)=='3c7ca54d59424542ada99adfcc85420287fbbd5c8a511e9baf705cb2b04051e7'
    book=json.loads(script_source.read_text('utf8'))
    assert len(book)==305 and len({(x['chapter'],x['section'],x['title']) for x in book})==305
    rng=random.Random(3052406)
    gate=Checks()
    rows=[]; rejected=Counter(); source_notes=[]
    texts=[pp.strip_non_cjk(''.join(x['content'])) for x in book]
    assert len(set(texts))==305 and sum(map(len,texts))==29646
    def push(name,q,kind,target):
        prompt='[POEM]\n'+q
        assert all(c not in prompt+target for c in '＿_') and pp.strip_non_cjk(target)==target
        ident=hashlib.sha256((name+'|'+prompt).encode()).hexdigest()[:22]
        r=dict(id='p305_'+ident,kind='poem',prefix='[POEM]',prompt=prompt,target=target,image='',
               meta=dict(group_id='public305:'+name,source='chinese-poetry:shijing',protocol='public305_recall_v1',mode=kind,split='train'))
        if not gate.admit(r,V):return False
        rows.append(r);return True
    for idx,(doc,text) in enumerate(zip(book,texts)):
        name='·'.join([doc[k] for k in ('chapter','section','title')])
        assert push(name,'《诗经》完整背诵《'+name+'》。从篇首连写全篇汉字，不要篇名和标点。','title',text)
        lines=[pp.strip_non_cjk(l) for l in doc['content']]
        candidates=[]
        for n in (8,4,12):
            for s in [lines[-1],lines[0],*lines[1:-1]]:
                if len(s)>=n:candidates.extend([s[:n],s[-n:]])
        for n in (8,7,10,12,5,6):
            indices=list(range(0,len(text)-n+1))
            rng.shuffle(indices)
            candidates.extend([text[j:j+n] for j in indices[:10]])
        seen=set();num=0
        for fragment in candidates:
            if num==7:break
            if fragment in seen or len(fragment)<4:continue
            seen.add(fragment)
            if any(fragment in s for j,s in enumerate(texts) if idx!=j):
                rejected['not_unique']+=1;continue
            if push(name,recall_prompt(fragment).split('\n',1)[1],'fragment',text):
                num+=1
            else:rejected['guard']+=1
        if num<7:raise ValueError(f'Only {num} valid cues at source index {idx}')
        source_notes.append(dict(source_index=idx,full_text_hash=hashlib.sha256(text.encode()).hexdigest(),chars=len(text),cue_count=num))
    assert len(rows)==2440 and all(r['target'] in texts for r in rows)
    replay=V/'evidence/b4/train.jsonl'
    assert sha(replay)=='f8e17a24beb3d9bf6c817804d424a91be549ccaa4c8709c28f9b06e6467deadd'
    others=[r for r in read(replay) if r['kind']!='poem']
    rng.shuffle(others)
    for t in others[:632]:
        assert t['meta']['split']=='train' and gate.admit(t,V/'s1')
        rows.append(t)
    rng.shuffle(rows)
    assert len(rows)==len({r['id'] for r in rows})==3072
    folder=D/'pools'/pool
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/'train.jsonl'
    data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
    if out.exists():assert data==out.read_bytes()
    out.write_bytes(data)
    res=dict(tag=pool,regime='public305_known_text_not_title_holdout',n=len(rows),
        title_key_count=len(source_notes),different_titles=len(set(x['title'] for x in book)),
        unique_verse_chars=sum(map(len,texts)),source_sha256=sha(script_source),sha256=sha(out),
        kinds=Counter(r['kind'] for r in rows),modes=Counter(r['meta']['mode'] for r in rows if r['kind']=='poem'),
        new_masked_records=0,rejected=rejected)
    (folder/'coverage.json').write_text(json.dumps(source_notes,indent=2)+'\n','utf8')
    (folder/'manifest.json').write_text(json.dumps(res,indent=2)+'\n','utf8')
    print(res)
if __name__=='__main__':make()
